from __future__ import annotations

import csv
import glob
import hashlib
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq


def make_mol_id(prefix: str, *parts: Any, hash_len: int = 10) -> str:
    """Create a deterministic, filesystem-safe molecule identifier."""
    raw = "|".join(str(p) for p in parts)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:hash_len]
    return f"{prefix}_{digest}"


def _make_task(
    mol_id: str,
    source: str,
    payload: dict[str, Any],
    primary_engine: str,
    primary_params: dict[str, Any] | None = None,
    pre_relax_engine: str | None = None,
    pre_relax_params: dict[str, Any] | None = None,
    smiles: str | None = None,
    store_topology: bool = True,
    require_pre_relax_converged: bool = False,
) -> dict[str, Any]:
    """Assemble a JSON-serializable task specification for Dask workers."""
    pre_relax = None
    if pre_relax_engine:
        pre_relax = {
            "engine": str(pre_relax_engine),
            "params": dict(pre_relax_params or {}),
            "require_converged": bool(require_pre_relax_converged),
        }

    return {
        "mol_id": str(mol_id),
        "smiles": str(smiles) if smiles is not None else None,
        "source": str(source),
        "payload": payload,
        "pre_relax": pre_relax,
        "primary": {
            "engine": str(primary_engine),
            "params": dict(primary_params or {}),
        },
        "store_topology": bool(store_topology),
    }


def _count_xyz_frames(path: Path) -> int:
    """Fast O(N) XYZ/ExtXYZ frame counter that avoids parsing coordinates into memory."""
    frames = 0
    try:
        with open(path, "r", encoding="utf-8") as fh:
            while True:
                header = fh.readline()
                if not header:
                    break
                header = header.strip()
                if not header:
                    continue
                n_atoms = int(header)
                if fh.readline() == "":  # comment line
                    break
                for _ in range(n_atoms):
                    if fh.readline() == "":
                        return max(frames, 1)
                frames += 1
        return frames
    except Exception:
        from ase.io import read as ase_read

        return len(ase_read(str(path), index=":"))


def _count_sdf_records(path: Path) -> int:
    """Fast SDF record counter using $$$$ delimiters."""
    count = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("$$$$"):
                count += 1
    return count if count > 0 else 1


def _count_frames(path: Path) -> int:
    ext = path.suffix.lower()
    if ext in {".xyz", ".extxyz"}:
        return _count_xyz_frames(path)
    if ext in {".sdf", ".sd"}:
        return _count_sdf_records(path)
    return 1


def _resolve_input_paths(
    paths: str | Path | Iterable[str | Path],
    extensions: tuple[str, ...] = (".xyz", ".extxyz", ".sdf", ".mol", ".pdb"),
) -> list[Path]:
    """Expand a glob string, directory path, or list of file paths into sorted Paths."""
    if isinstance(paths, (str, Path)):
        raw = str(paths)
        if any(ch in raw for ch in ("*", "?", "[")):
            matched = [Path(p) for p in sorted(glob.glob(raw, recursive=True))]
            return [p for p in matched if p.is_file()]
        p = Path(paths)
        if p.is_dir():
            ext_set = {e.lower() for e in extensions}
            return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in ext_set)
        if p.is_file():
            return [p]
        raise FileNotFoundError(f"Input path not found: '{paths}'")

    resolved: list[Path] = []
    for item in paths:
        resolved.extend(_resolve_input_paths(item, extensions=extensions))
    return resolved


def tasks_from_files(
    paths: str | Path | Iterable[str | Path],
    primary_engine: str,
    primary_params: dict[str, Any] | None = None,
    pre_relax_engine: str | None = None,
    pre_relax_params: dict[str, Any] | None = None,
    store_topology: bool = True,
    require_pre_relax_converged: bool = False,
) -> list[dict[str, Any]]:
    """Create lightweight file-backed tasks from XYZ, ExtXYZ, SDF, MOL, or PDB files."""
    file_list = _resolve_input_paths(paths)
    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for fpath in file_list:
        abs_path = str(fpath.resolve())
        n_frames = _count_frames(fpath)
        stem = fpath.stem

        for frame_idx in range(n_frames):
            mol_id = f"{stem}_f{frame_idx:05d}" if n_frames > 1 else stem
            if mol_id in seen_ids:
                # Disambiguate identical filenames from different subdirectories
                mol_id = make_mol_id(stem, abs_path, frame_idx, hash_len=8)
            seen_ids.add(mol_id)

            tasks.append(
                _make_task(
                    mol_id=mol_id,
                    source="file",
                    payload={"path": abs_path, "frame_idx": frame_idx},
                    primary_engine=primary_engine,
                    primary_params=primary_params,
                    pre_relax_engine=pre_relax_engine,
                    pre_relax_params=pre_relax_params,
                    store_topology=store_topology,
                    require_pre_relax_converged=require_pre_relax_converged,
                )
            )
    return tasks


def tasks_from_smiles_csv(
    csv_path: str | Path,
    primary_engine: str,
    primary_params: dict[str, Any] | None = None,
    pre_relax_engine: str | None = None,
    pre_relax_params: dict[str, Any] | None = None,
    mode: str = "smiles",
    linker_atom: str = "Br",
    n_repeats: int = 4,
    shift: float = 1.0,
    build_ff: str = "MMFF",
    build_ff_steps: int = 150,
    embed_seed: int = 42,
    store_topology: bool = True,
    require_pre_relax_converged: bool = False,
) -> list[dict[str, Any]]:
    """Create on-the-fly generation tasks from a CSV/TSV file.

    Supported `mode` values:
      - `"smiles"`: expects column `smiles` (and optional `mol_id`).
      - `"pysoftk_linear"`: expects `smiles_a` (and optional `smiles_b` for alternating
        copolymers, plus optional per-row overrides `mol_id`, `linker_atom`, `n_repeats`, `shift`).
    """
    mode_norm = mode.lower().strip()
    if mode_norm not in {"smiles", "pysoftk_linear"}:
        raise ValueError(f"Unsupported CSV mode '{mode}'. Choose 'smiles' or 'pysoftk_linear'.")

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: '{csv_path}'")

    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for row_idx, row in enumerate(reader):
            row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}

            if mode_norm == "smiles":
                smi = row.get("smiles")
                if not smi:
                    continue
                mol_id = row.get("mol_id") or make_mol_id("mol", row_idx, smi)
                payload = {"smiles": smi, "seed": int(row.get("seed") or embed_seed)}
                label_smiles = smi
            else:
                smi_a = row.get("smiles_a") or row.get("smiles")
                if not smi_a:
                    continue
                smi_b = row.get("smiles_b") or None
                row_linker = row.get("linker_atom") or linker_atom
                row_repeats = int(row["n_repeats"]) if row.get("n_repeats") else int(n_repeats)
                row_shift = float(row["shift"]) if row.get("shift") else float(shift)

                label_smiles = f"{smi_a}.{smi_b}" if smi_b else smi_a
                mol_id = row.get("mol_id") or make_mol_id(
                    "poly", smi_a, smi_b or "", row_linker, row_repeats, row_shift
                )
                payload = {
                    "smiles_a": smi_a,
                    "smiles_b": smi_b,
                    "linker_atom": row_linker,
                    "n_repeats": row_repeats,
                    "shift": row_shift,
                    "build_ff": row.get("build_ff") or build_ff,
                    "build_ff_steps": int(row.get("build_ff_steps") or build_ff_steps),
                }

            if mol_id in seen_ids:
                mol_id = f"{mol_id}_{row_idx}"
            seen_ids.add(mol_id)

            tasks.append(
                _make_task(
                    mol_id=mol_id,
                    source=mode_norm,
                    payload=payload,
                    primary_engine=primary_engine,
                    primary_params=primary_params,
                    pre_relax_engine=pre_relax_engine,
                    pre_relax_params=pre_relax_params,
                    smiles=label_smiles,
                    store_topology=store_topology,
                    require_pre_relax_converged=require_pre_relax_converged,
                )
            )
    return tasks


def tasks_from_parquet(
    db_dir: str | Path,
    primary_engine: str,
    primary_params: dict[str, Any] | None = None,
    pre_relax_engine: str | None = None,
    pre_relax_params: dict[str, Any] | None = None,
    only_ok: bool = True,
    energy_ev_max: float | None = None,
    limit: int | None = None,
    store_topology: bool = True,
    require_pre_relax_converged: bool = False,
) -> list[dict[str, Any]]:
    """Build Stage-2 tasks directly from Stage-1 Parquet shards without reading coordinates on Rank 0."""
    shards = sorted(Path(db_dir).glob("shard_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.parquet files found in '{db_dir}'.")

    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    meta_cols = ["mol_id", "status", "smiles", "energy_ev"]

    for shard in shards:
        pf = pq.ParquetFile(shard)
        abs_shard = str(shard.resolve())

        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=meta_cols)
            mol_ids = tbl["mol_id"].to_pylist()
            statuses = tbl["status"].to_pylist()
            smiles_col = tbl["smiles"].to_pylist()
            energies = tbl["energy_ev"].to_pylist()

            for row_in_group, (mid, status, smi, energy) in enumerate(
                zip(mol_ids, statuses, smiles_col, energies)
            ):
                if mid is None or mid in seen_ids:
                    continue
                if only_ok and status != "ok":
                    continue
                if energy_ev_max is not None and (energy is None or energy > energy_ev_max):
                    continue

                seen_ids.add(mid)
                tasks.append(
                    _make_task(
                        mol_id=mid,
                        source="parquet",
                        payload={
                            "shard_path": abs_shard,
                            "row_group": rg_idx,
                            "row_in_group": row_in_group,
                        },
                        primary_engine=primary_engine,
                        primary_params=primary_params,
                        pre_relax_engine=pre_relax_engine,
                        pre_relax_params=pre_relax_params,
                        smiles=smi,
                        store_topology=store_topology,
                        require_pre_relax_converged=require_pre_relax_converged,
                    )
                )
                if limit is not None and len(tasks) >= limit:
                    return tasks

    return tasks


def build_tasks_from_config(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a task list from a parsed YAML campaign configuration dictionary."""
    inp = config.get("inputs", {})
    pipe = config.get("pipeline", {})

    primary_cfg = dict(pipe.get("primary") or {})
    primary_engine = primary_cfg.pop("engine", None)
    if not primary_engine:
        raise ValueError("Config requires `pipeline.primary.engine`.")

    pre_cfg = dict(pipe.get("pre_relax") or {})
    pre_engine = pre_cfg.pop("engine", None)
    require_pre_conv = bool(pre_cfg.pop("require_converged", False))
    store_topology = bool(pipe.get("store_topology", True))

    mode = str(inp.get("mode", "files")).lower().strip()
    path = inp.get("path")
    if not path:
        raise ValueError("Config requires `inputs.path`.")

    if mode in {"files", "xyz_glob"}:
        return tasks_from_files(
            paths=path,
            primary_engine=primary_engine,
            primary_params=primary_cfg,
            pre_relax_engine=pre_engine,
            pre_relax_params=pre_cfg,
            store_topology=store_topology,
            require_pre_relax_converged=require_pre_conv,
        )

    if mode in {"smiles_csv", "smiles", "pysoftk_linear"}:
        csv_mode = "smiles" if mode == "smiles" else (
            str(inp.get("builder", "pysoftk_linear")) if mode == "smiles_csv" else "pysoftk_linear"
        )
        return tasks_from_smiles_csv(
            csv_path=path,
            primary_engine=primary_engine,
            primary_params=primary_cfg,
            pre_relax_engine=pre_engine,
            pre_relax_params=pre_cfg,
            mode=csv_mode,
            linker_atom=str(inp.get("linker_atom", "Br")),
            n_repeats=int(inp.get("repeat_units", inp.get("n_repeats", 4))),
            shift=float(inp.get("shift", 1.0)),
            build_ff=str(inp.get("build_ff", "MMFF")),
            build_ff_steps=int(inp.get("build_ff_steps", 150)),
            store_topology=store_topology,
            require_pre_relax_converged=require_pre_conv,
        )

    if mode == "parquet":
        return tasks_from_parquet(
            db_dir=path,
            primary_engine=primary_engine,
            primary_params=primary_cfg,
            pre_relax_engine=pre_engine,
            pre_relax_params=pre_cfg,
            only_ok=bool(inp.get("only_ok", True)),
            energy_ev_max=inp.get("energy_ev_max"),
            limit=inp.get("limit"),
            store_topology=store_topology,
            require_pre_relax_converged=require_pre_conv,
        )

    raise ValueError(f"Unsupported inputs.mode '{mode}'.")
