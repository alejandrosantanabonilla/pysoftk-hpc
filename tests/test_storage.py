import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as ase_read
from rdkit import Chem
from rdkit.Chem import AllChem

from pysoftk_hpc.storage import (
    ParquetShardSink,
    build_record,
    compact_shards,
    export_to_sdf,
    export_to_xyz,
    load_completed_ids,
    pack_geometry,
    query_table,
    row_to_atoms,
    row_to_rdkit_mol,
    summarize_database,
)


def _make_ethanol(with_forces: bool = False):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    positions = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    atoms = Atoms(symbols=symbols, positions=positions)
    if with_forces:
        forces = np.linspace(-0.1, 0.1, positions.size).reshape(positions.shape)
        atoms.calc = SinglePointCalculator(atoms, energy=-123.456, forces=forces)
    return atoms, mol


def test_unknown_schema_field_raises():
    with pytest.raises(KeyError, match="Unknown GEOMETRY_SCHEMA fields"):
        build_record(mol_id="bad", nonexistent_col=123)


def test_full_storage_lifecycle(tmp_path):
    db_dir = tmp_path / "raw_db"
    atoms, rd_mol = _make_ethanol(with_forces=True)
    geom = pack_geometry(atoms, rdkit_mol=rd_mol, include_forces=True)

    # Simulate an interrupted temp file that must be ignored by reader & sink
    db_dir.mkdir()
    (db_dir / "shard_99999.parquet.tmp").write_bytes(b"corrupt")

    with ParquetShardSink(db_dir, shard_size=2) as sink:
        sink.add(
            {
                "mol_id": "mol_001",
                "smiles": "CCO",
                "status": "ok",
                "engine": "gfnff",
                "energy_ev": -123.456,
                **geom,
            }
        )
        # First attempt fails; retry below succeeds -> deduplication should keep the 'ok' row
        sink.add(
            {
                "mol_id": "mol_002",
                "smiles": "CCO",
                "status": "failed",
                "engine": "pyscf",
                "error": "SCF did not converge",
            }
        )
        sink.add(
            {
                "mol_id": "mol_002",
                "smiles": "CCO",
                "status": "ok",
                "engine": "pyscf",
                "energy_ev": -130.25,
                **geom,
            }
        )
        sink.add(
            {
                "mol_id": "mol_003",
                "smiles": "CCO",
                "status": "failed",
                "engine": "psi4",
                "error": "Timeout",
            }
        )

    assert len(list(db_dir.glob("shard_*.parquet"))) == 2
    assert load_completed_ids(db_dir) == {"mol_001", "mol_002"}
    assert load_completed_ids(db_dir, include_failed=True) == {"mol_001", "mol_002", "mol_003"}

    # Summary check
    summary = summarize_database(db_dir)
    assert summary["shards"] == 2
    assert summary["total_rows"] == 4
    assert summary["ok"] == 2
    assert summary["failed"] == 2
    assert summary["energy_ev_min"] == pytest.approx(-130.25)

    # Query + lossless ASE/forces + RDKit reconstruction
    hits = query_table(db_dir, filter_expr=ds.field("energy_ev") < -125.0)
    assert hits.num_rows == 1
    row = hits.to_pylist()[0]
    assert row["mol_id"] == "mol_002"

    rebuilt_atoms = row_to_atoms(row, attach_results=True)
    assert np.array_equal(rebuilt_atoms.get_atomic_numbers(), atoms.get_atomic_numbers())
    assert np.allclose(rebuilt_atoms.get_positions(), atoms.get_positions(), atol=1e-12)
    assert np.allclose(rebuilt_atoms.get_forces(), atoms.get_forces(), atol=1e-12)

    rebuilt_mol = row_to_rdkit_mol(row)
    assert rebuilt_mol.GetNumAtoms() == rd_mol.GetNumAtoms()
    assert rebuilt_mol.GetNumBonds() == rd_mol.GetNumBonds()
    assert rebuilt_mol.GetProp("_Name") == "mol_002"

    # Compaction with deduplication (4 raw rows -> 3 unique mol_ids, keeping mol_002 'ok')
    compacted_dir = tmp_path / "compacted_db"
    with pytest.raises(ValueError, match="different directory"):
        compact_shards(db_dir, db_dir)

    out_shards = compact_shards(db_dir, compacted_dir, rows_per_shard=10, deduplicate=True)
    assert len(out_shards) == 1
    compacted_tbl = pq.read_table(out_shards[0])
    assert compacted_tbl.num_rows == 3
    assert load_completed_ids(compacted_dir) == {"mol_001", "mol_002"}

    # Streaming export to extxyz & SDF
    xyz_out = tmp_path / "hits.xyz"
    sdf_out = tmp_path / "hits.sdf"
    assert export_to_xyz(compacted_dir, xyz_out) == 2
    assert export_to_sdf(compacted_dir, sdf_out) == 2

    frames = ase_read(str(xyz_out), index=":")
    assert len(frames) == 2
    assert frames[0].info["mol_id"] == "mol_001"

    mols = [m for m in Chem.SDMolSupplier(str(sdf_out), removeHs=False) if m is not None]
    assert len(mols) == 2
    assert mols[1].GetProp("_Name") == "mol_002"
