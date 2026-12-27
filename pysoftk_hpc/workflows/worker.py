from __future__ import annotations

from importlib import metadata
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from ase import Atoms
from ase.io import read as ase_read
from rdkit import Chem
from rdkit.Chem import AllChem

from pysoftk_hpc.engines import run_engine
from pysoftk_hpc.storage import build_record, pack_geometry, row_to_atoms, row_to_rdkit_mol

_PYSOFTK_VERSION: str | None = None


def _get_pysoftk_version() -> str:
    global _PYSOFTK_VERSION
    if _PYSOFTK_VERSION is None:
        try:
            _PYSOFTK_VERSION = metadata.version("pysoftk")
        except Exception:
            try:
                import pysoftk

                _PYSOFTK_VERSION = str(getattr(pysoftk, "__version__", "unknown"))
            except Exception:
                _PYSOFTK_VERSION = "unknown"
    return _PYSOFTK_VERSION


def _rdkit_to_atoms(mol: Chem.Mol) -> Atoms:
    """Convert a 3D RDKit Mol with conformer into an ASE Atoms object."""
    if mol.GetNumConformers() == 0:
        raise ValueError("RDKit Mol has no 3D conformer.")
    conf = mol.GetConformer()
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    positions = np.array(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    return Atoms(numbers=numbers, positions=positions)


def _pysoftk_poly_to_atoms_and_rdkit(poly: Any) -> tuple[Atoms, Chem.Mol | None]:
    """Convert a PySoftK polymer (pybel.Molecule, rdkit.Chem.Mol, or ase.Atoms) to (Atoms, rdkit_mol)."""
    if isinstance(poly, Atoms):
        return poly.copy(), None

    if isinstance(poly, Chem.Mol):
        return _rdkit_to_atoms(poly), poly

    # OpenBabel / pybel.Molecule
    if hasattr(poly, "atoms") and hasattr(poly, "write"):
        numbers = [int(a.atomicnum) for a in poly.atoms]
        positions = np.array([list(a.coords) for a in poly.atoms], dtype=np.float64)
        atoms = Atoms(numbers=numbers, positions=positions)

        rd_mol: Chem.Mol | None = None
        try:
            from pysoftk.calculators.openmm_calc import _to_rdkit_mol

            rd_mol = _to_rdkit_mol(poly)
        except Exception:
            try:
                write_opts = {"3": True} if len(atoms) >= 999 else {}
                mol_block = poly.write("mol", opt=write_opts)
                rd_mol = Chem.MolFromMolBlock(mol_block, removeHs=False, sanitize=True)
            except Exception:
                rd_mol = None

        if rd_mol is not None and rd_mol.GetNumAtoms() != len(atoms):
            rd_mol = None
        return atoms, rd_mol

    raise TypeError(f"Unsupported PySoftK polymer type: {type(poly).__name__}")


def _load_from_file(payload: dict[str, Any]) -> tuple[Atoms, Chem.Mol | None, str | None]:
    path = Path(payload["path"])
    frame_idx = int(payload.get("frame_idx", 0))
    ext = path.suffix.lower()

    if ext in {".sdf", ".sd"}:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
        rd_mol = supplier[frame_idx]
        if rd_mol is None:
            raise ValueError(f"RDKit failed to parse SDF record {frame_idx} from '{path}'.")
        atoms = _rdkit_to_atoms(rd_mol)
        smiles = Chem.MolToSmiles(Chem.RemoveHs(rd_mol))
        return atoms, rd_mol, smiles

    if ext == ".mol":
        rd_mol = Chem.MolFromMolFile(str(path), removeHs=False)
        if rd_mol is None:
            raise ValueError(f"RDKit failed to parse MOL file '{path}'.")
        atoms = _rdkit_to_atoms(rd_mol)
        smiles = Chem.MolToSmiles(Chem.RemoveHs(rd_mol))
        return atoms, rd_mol, smiles

    atoms = ase_read(str(path), index=frame_idx)
    if isinstance(atoms, list):
        atoms = atoms[0]
    return atoms, None, None


def _build_from_smiles(payload: dict[str, Any]) -> tuple[Atoms, Chem.Mol, str]:
    smi = str(payload["smiles"])
    seed = int(payload.get("seed", 42))

    base = Chem.MolFromSmiles(smi)
    if base is None:
        raise ValueError(f"Invalid SMILES: '{smi}'")
    mol = Chem.AddHs(base)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise RuntimeError(f"RDKit 3D embedding failed for SMILES: '{smi}'")

    # Quick MMFF/UFF cleanup so initial coordinates are clash-free
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=200)

    return _rdkit_to_atoms(mol), mol, smi


def _build_from_pysoftk_linear(payload: dict[str, Any]) -> tuple[Atoms, Chem.Mol | None, str]:
    from pysoftk.linear_polymer.linear_polymer import Lp
    from pysoftk.linear_polymer.super_monomer import Sm

    smi_a = str(payload["smiles_a"])
    smi_b = payload.get("smiles_b")
    linker_atom = str(payload.get("linker_atom", "Br"))
    n_repeats = int(payload.get("n_repeats", 4))
    shift = float(payload.get("shift", 1.0))
    build_ff = str(payload.get("build_ff", "MMFF"))
    build_ff_steps = int(payload.get("build_ff_steps", 150))

    mol_a = Chem.MolFromSmiles(smi_a)
    if mol_a is None:
        raise ValueError(f"Invalid smiles_a: '{smi_a}'")

    if smi_b:
        mol_b = Chem.MolFromSmiles(str(smi_b))
        if mol_b is None:
            raise ValueError(f"Invalid smiles_b: '{smi_b}'")
        unit_mol = Sm(mol_a, mol_b, linker_atom).mon_to_poly()
        label_smiles = f"{smi_a}.{smi_b}"
    else:
        unit_mol = mol_a
        label_smiles = smi_a

    poly = Lp(unit_mol, linker_atom, n_repeats, shift=shift).linear_polymer(
        build_ff, build_ff_steps
    )
    atoms, rd_mol = _pysoftk_poly_to_atoms_and_rdkit(poly)
    return atoms, rd_mol, label_smiles


def _load_from_parquet(payload: dict[str, Any]) -> tuple[Atoms, Chem.Mol | None, str | None]:
    shard_path = Path(payload["shard_path"])
    row_group = int(payload["row_group"])
    row_in_group = int(payload["row_in_group"])

    pf = pq.ParquetFile(shard_path)
    table = pf.read_row_group(row_group)
    row = table.slice(row_in_group, 1).to_pylist()[0]

    atoms = row_to_atoms(row, attach_results=False)
    rd_mol = row_to_rdkit_mol(row) if row.get("bonds") else None
    return atoms, rd_mol, row.get("smiles")


def _load_structure(task: dict[str, Any]) -> tuple[Atoms, Chem.Mol | None, str | None]:
    source = str(task["source"]).lower().strip()
    payload = dict(task["payload"])

    if source == "file":
        return _load_from_file(payload)
    if source == "smiles":
        return _build_from_smiles(payload)
    if source == "pysoftk_linear":
        return _build_from_pysoftk_linear(payload)
    if source == "parquet":
        return _load_from_parquet(payload)
    raise ValueError(f"Unknown task source '{source}'.")


def _prepare_engine_params(
    engine_name: str,
    raw_params: dict[str, Any],
    rd_mol: Chem.Mol | None,
) -> dict[str, Any]:
    params = dict(raw_params or {})
    if engine_name.lower().strip() in {"openmm", "pysoftk_openmm"} and rd_mol is not None:
        params.setdefault("rdkit_mol", rd_mol)
    return params


def execute_task(task: dict[str, Any]) -> dict[str, Any]:
    """Stateless Dask worker entry point.

    Flow: load/build structure -> optional pre-relax -> primary engine -> pack Parquet record.
    All exceptions are captured and returned as a schema-valid `status='failed'` record.
    """
    t0 = time.perf_counter()
    mol_id = str(task.get("mol_id", "unknown"))
    smiles = task.get("smiles")
    primary_cfg = task.get("primary") or {}
    primary_engine = str(primary_cfg.get("engine", "unknown"))
    pre_cfg = task.get("pre_relax")
    pre_engine = str(pre_cfg["engine"]) if pre_cfg and pre_cfg.get("engine") else None
    node = platform.node() or "unknown"
    pysoftk_ver = _get_pysoftk_version()

    try:
        atoms, rd_mol, derived_smiles = _load_structure(task)
        if smiles is None and derived_smiles is not None:
            smiles = derived_smiles

        # 1. Optional pre-relaxation stage (e.g., OpenMM or GFN-FF before DFT)
        if pre_engine is not None:
            pre_params = _prepare_engine_params(pre_engine, pre_cfg.get("params", {}), rd_mol)
            pre_res = run_engine(pre_engine, atoms, pre_params)
            if pre_cfg.get("require_converged", False) and not pre_res.converged:
                raise RuntimeError(f"Pre-relax engine '{pre_engine}' did not converge.")
            atoms = pre_res.atoms

        # 2. Primary engine evaluation
        primary_params = _prepare_engine_params(
            primary_engine, primary_cfg.get("params", {}), rd_mol
        )
        res = run_engine(primary_engine, atoms, primary_params)

        include_forces = bool(primary_params.get("include_forces", False))
        store_topology = bool(task.get("store_topology", True))
        geom_fields = pack_geometry(
            res.atoms,
            rdkit_mol=rd_mol if store_topology else None,
            include_forces=include_forces,
        )

        return build_record(
            mol_id=mol_id,
            smiles=smiles,
            status="ok",
            engine=primary_engine,
            pre_relax_engine=pre_engine,
            pysoftk_version=pysoftk_ver,
            wall_s=round(time.perf_counter() - t0, 4),
            node=node,
            error=None,
            **res.to_record_fields(),
            **geom_fields,
        )

    except Exception as exc:
        return build_record(
            mol_id=mol_id,
            smiles=smiles,
            status="failed",
            engine=primary_engine,
            pre_relax_engine=pre_engine,
            pysoftk_version=pysoftk_ver,
            wall_s=round(time.perf_counter() - t0, 4),
            node=node,
            error=f"{type(exc).__name__}: {exc}",
        )
