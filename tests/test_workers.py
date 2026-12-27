import json

import numpy as np
import pytest
from ase import Atoms
from ase.io import write as ase_write

from pysoftk_hpc.engines import EngineResult, register_engine
from pysoftk_hpc.inputs import (
    tasks_from_files,
    tasks_from_parquet,
    tasks_from_smiles_csv,
)
from pysoftk_hpc.storage import ParquetShardSink, row_to_atoms, row_to_rdkit_mol
from pysoftk_hpc.workflows import execute_task


@pytest.fixture(autouse=True)
def _register_mock_engines():
    def mock_pre(atoms, params):
        work = atoms.copy()
        work.positions += 0.01  # tiny verifiable shift
        res = EngineResult(atoms=work, energy_ev=-5.0, method="mock-ff", converged=True, opt_steps=2)
        res.attach_singlepoint()
        return res

    def mock_qm(atoms, params):
        work = atoms.copy()
        forces = np.full((len(work), 3), 0.02, dtype=np.float64) if params.get("include_forces") else None
        res = EngineResult(
            atoms=work,
            energy_ev=-272.11386,
            energy_hartree=-10.0,
            method=params.get("xc", "PBE"),
            basis=params.get("basis", "def2-SVP"),
            converged=True,
            homo_ev=-5.4,
            lumo_ev=-2.1,
            dipole_debye=1.85,
            forces=forces,
        )
        res.attach_singlepoint()
        return res

    register_engine("mock_pre", mock_pre, overwrite=True)
    register_engine("mock_qm", mock_qm, overwrite=True)


def test_multiframe_xyz_tasks_and_worker(tmp_path):
    xyz = tmp_path / "conformers.xyz"
    frames = [
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.80]]),
    ]
    ase_write(str(xyz), frames, format="xyz")

    tasks = tasks_from_files(
        xyz,
        primary_engine="mock_qm",
        primary_params={"include_forces": True},
        pre_relax_engine="mock_pre",
    )
    assert len(tasks) == 2
    assert tasks[0]["mol_id"] == "conformers_f00000"
    assert tasks[1]["mol_id"] == "conformers_f00001"
    # Verify task dict is strictly JSON-serializable for Dask scheduler efficiency
    json.dumps(tasks)

    rec = execute_task(tasks[0])
    assert rec["status"] == "ok"
    assert rec["pre_relax_engine"] == "mock_pre"
    assert rec["energy_hartree"] == pytest.approx(-10.0)
    assert len(rec["forces"]) == 6


def test_smiles_csv_to_stage2_parquet_chaining(tmp_path):
    csv_file = tmp_path / "mols.csv"
    csv_file.write_text("mol_id,smiles\nethanol,CCO\nbad_mol,NOT_A_SMILES\n", encoding="utf-8")

    stage1_tasks = tasks_from_smiles_csv(
        csv_file,
        primary_engine="mock_pre",
        mode="smiles",
        store_topology=True,
    )
    assert len(stage1_tasks) == 2

    stage1_dir = tmp_path / "stage1_db"
    with ParquetShardSink(stage1_dir, shard_size=10) as sink:
        for task in stage1_tasks:
            sink.add(execute_task(task))

    # Stage 2 reads only 'ok' molecules directly from Stage-1 Parquet shards
    stage2_tasks = tasks_from_parquet(
        stage1_dir,
        primary_engine="mock_qm",
        primary_params={"xc": "B3LYP", "basis": "def2-SVP"},
    )
    assert len(stage2_tasks) == 1
    assert stage2_tasks[0]["mol_id"] == "ethanol"

    rec2 = execute_task(stage2_tasks[0])
    assert rec2["status"] == "ok"
    assert rec2["method"] == "B3LYP"
    assert rec2["bonds"] is not None  # Topology survived Stage 1 -> Stage 2 losslessly

    atoms = row_to_atoms(rec2)
    rd_mol = row_to_rdkit_mol(rec2)
    assert len(atoms) == 9
    assert rd_mol.GetNumAtoms() == 9


def test_pysoftk_linear_polymer_worker(tmp_path):
    pytest.importorskip("pysoftk")
    csv_file = tmp_path / "polymers.csv"
    csv_file.write_text(
        "mol_id,smiles_a,smiles_b,n_repeats\n"
        "copoly_1,c1cc(ccc1Br)Br,c1cc(sc1Br)Br,2\n",
        encoding="utf-8",
    )

    tasks = tasks_from_smiles_csv(
        csv_file,
        primary_engine="mock_qm",
        mode="pysoftk_linear",
        linker_atom="Br",
    )
    rec = execute_task(tasks[0])
    assert rec["status"] == "ok"
    assert rec["n_atoms"] > 20
    assert rec["bonds"] is not None
