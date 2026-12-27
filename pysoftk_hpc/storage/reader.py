from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.dataset as ds
from ase.io import write as ase_write
from rdkit import Chem

from .geometry import row_to_atoms, row_to_rdkit_mol
from .schema import GEOMETRY_SCHEMA

_GEOM_COLUMNS = [
    "mol_id",
    "smiles",
    "engine",
    "method",
    "basis",
    "energy_ev",
    "energy_hartree",
    "homo_ev",
    "lumo_ev",
    "n_atoms",
    "atomic_numbers",
    "positions",
    "forces",
    "cell",
    "formal_charges",
    "bonds",
]


def _list_shards(db_dir: str | Path) -> list[Path]:
    return sorted(Path(db_dir).glob("shard_*.parquet"))


def open_dataset(db_dir: str | Path) -> ds.Dataset:
    """Open a directory of Parquet shards as a PyArrow Dataset (ignores .tmp files)."""
    shards = _list_shards(db_dir)
    if not shards:
        raise FileNotFoundError(f"No shard_*.parquet files found in '{db_dir}'.")
    return ds.dataset([str(s) for s in shards], format="parquet", schema=GEOMETRY_SCHEMA)


def summarize_database(db_dir: str | Path) -> dict[str, Any]:
    """Return fast metadata statistics without reading coordinate or force arrays."""
    shards = _list_shards(db_dir)
    if not shards:
        return {"shards": 0, "total_rows": 0, "ok": 0, "failed": 0, "size_mb": 0.0}

    size_mb = sum(s.stat().st_size for s in shards) / (1024 * 1024)
    dataset = open_dataset(db_dir)
    meta = dataset.to_table(columns=["status", "engine", "energy_ev"])

    statuses = Counter(meta["status"].to_pylist())
    engines = Counter(e for e in meta["engine"].to_pylist() if e is not None)
    energies = [e for e in meta["energy_ev"].to_pylist() if e is not None]

    return {
        "shards": len(shards),
        "total_rows": meta.num_rows,
        "ok": statuses.get("ok", 0),
        "failed": statuses.get("failed", 0),
        "engines": dict(engines),
        "energy_ev_min": min(energies) if energies else None,
        "energy_ev_max": max(energies) if energies else None,
        "size_mb": round(size_mb, 3),
    }


def query_table(
    db_dir: str | Path,
    filter_expr: ds.Expression | None = None,
    columns: list[str] | None = None,
    only_ok: bool = True,
    limit: int | None = None,
) -> pa.Table:
    """Query the sharded Parquet database using columnar predicate pushdown."""
    dataset = open_dataset(db_dir)
    expr = ds.field("status") == "ok" if only_ok else None
    if filter_expr is not None:
        expr = filter_expr if expr is None else (expr & filter_expr)

    table = dataset.to_table(filter=expr, columns=columns)
    if limit is not None:
        table = table.slice(0, int(limit))
    return table


def iter_records(
    db_dir: str | Path,
    filter_expr: ds.Expression | None = None,
    columns: list[str] | None = None,
    only_ok: bool = True,
    batch_size: int = 1024,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream matching records in bounded Arrow batches to keep memory constant."""
    dataset = open_dataset(db_dir)
    expr = ds.field("status") == "ok" if only_ok else None
    if filter_expr is not None:
        expr = filter_expr if expr is None else (expr & filter_expr)

    yielded = 0
    scanner = dataset.scanner(columns=columns, filter=expr, batch_size=batch_size)
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            yield row
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def export_to_xyz(
    db_dir: str | Path,
    output_xyz: str | Path,
    filter_expr: ds.Expression | None = None,
    limit: int | None = None,
    extxyz: bool = True,
    attach_results: bool = True,
) -> int:
    """Stream selected records from Parquet directly into a multi-frame XYZ/ExtXYZ file."""
    out_path = Path(output_xyz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "extxyz" if extxyz else "xyz"

    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in iter_records(
            db_dir,
            filter_expr=filter_expr,
            columns=_GEOM_COLUMNS,
            only_ok=True,
            limit=limit,
        ):
            atoms = row_to_atoms(row, attach_results=attach_results)
            ase_write(fh, atoms, format=fmt)
            count += 1
    return count


def export_to_sdf(
    db_dir: str | Path,
    output_sdf: str | Path,
    filter_expr: ds.Expression | None = None,
    limit: int | None = None,
) -> int:
    """Stream selected records into a multi-molecule SDF preserving bond orders and tags."""
    out_path = Path(output_sdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    writer = Chem.SDWriter(str(out_path))
    try:
        for row in iter_records(
            db_dir,
            filter_expr=filter_expr,
            columns=_GEOM_COLUMNS,
            only_ok=True,
            limit=limit,
        ):
            writer.write(row_to_rdkit_mol(row))
            count += 1
    finally:
        writer.close()
    return count
