from __future__ import annotations

import json

import pytest
import yaml
from ase import Atoms
from ase.io import read as ase_read

from pysoftk_hpc.cli import main as cli_main
from pysoftk_hpc.engines import EngineResult, register_engine
from pysoftk_hpc.inputs import tasks_from_smiles_csv
from pysoftk_hpc.storage import load_completed_ids, summarize_database
from pysoftk_hpc.workflows import run_campaign


def _register_deterministic_mock() -> None:
    def mock_fast(atoms: Atoms, params: dict) -> EngineResult:
        if params.get("fail_heavy") and len(atoms) > 10:
            raise RuntimeError("Simulated SCF divergence")
        work = atoms.copy()
        energy_ev = -10.0 * len(work)
        res = EngineResult(
            atoms=work,
            energy_ev=energy_ev,
            energy_hartree=energy_ev / 27.211386245988,
            method="mock-dft",
            basis="sto-3g",
            converged=True,
        )
        res.attach_singlepoint()
        return res

    register_engine("mock_fast", mock_fast, overwrite=True)


def test_local_runner_sliding_window_and_resume(tmp_path):
    _register_deterministic_mock()

    csv_file = tmp_path / "mols.csv"
    csv_file.write_text(
        "mol_id,smiles\n"
        "water,O\n"
        "methane,C\n"
        "ethanol,CCO\n"
        "butane,CCCC\n",
        encoding="utf-8",
    )
    db_dir = tmp_path / "db"

    # Run 1: butane (14 atoms) fails; water/methane/ethanol succeed
    tasks_run1 = tasks_from_smiles_csv(
        csv_file,
        primary_engine="mock_fast",
        primary_params={"fail_heavy": True},
        mode="smiles",
    )
    summary1 = run_campaign(
        tasks=tasks_run1,
        output_dir=db_dir,
        backend="local",
        n_workers=2,
        processes=False,  # keeps in-process mock registry visible to LocalCluster workers
        max_in_flight=2,
        shard_size=2,
        resume=True,
    )
    assert summary1["ok"] == 3
    assert summary1["failed"] == 1
    assert summary1["skipped_completed"] == 0
    assert load_completed_ids(db_dir) == {"water", "methane", "ethanol"}

    # Run 2: resume=True with retry_failed=True -> skips 3 'ok' rows, retries only 'butane'
    tasks_run2 = tasks_from_smiles_csv(
        csv_file,
        primary_engine="mock_fast",
        primary_params={"fail_heavy": False},
        mode="smiles",
    )
    summary2 = run_campaign(
        tasks=tasks_run2,
        output_dir=db_dir,
        backend="local",
        n_workers=2,
        processes=False,
        max_in_flight=2,
        shard_size=2,
        resume=True,
        retry_failed=True,
    )
    assert summary2["skipped_completed"] == 3
    assert summary2["submitted"] == 1
    assert summary2["ok"] == 1
    assert summary2["failed"] == 0
    assert load_completed_ids(db_dir) == {"water", "methane", "ethanol", "butane"}

    # Run 3: everything done -> zero tasks submitted
    summary3 = run_campaign(
        tasks=tasks_run2,
        output_dir=db_dir,
        backend="local",
        n_workers=2,
        processes=False,
        resume=True,
    )
    assert summary3["skipped_completed"] == 4
    assert summary3["submitted"] == 0


def test_cli_end_to_end_with_native_gfnff(tmp_path, capsys):
    pytest.importorskip("gfnff")

    csv_file = tmp_path / "mols.csv"
    csv_file.write_text("mol_id,smiles\nwater,O\nmethane,C\n", encoding="utf-8")

    raw_db = tmp_path / "raw_db"
    compacted_db = tmp_path / "compacted_db"
    xyz_out = tmp_path / "exported.xyz"
    cfg_path = tmp_path / "campaign.yaml"

    config = {
        "output_dir": str(raw_db),
        "execution": {
            "backend": "local",
            "n_workers": 2,
            "processes": True,  # real multiprocessing workers using native gfnff
            "max_in_flight": 2,
            "shard_size": 1,
            "resume": True,
        },
        "inputs": {
            "mode": "smiles",
            "path": str(csv_file),
        },
        "pipeline": {
            "store_topology": True,
            "primary": {
                "engine": "gfnff",
                "mode": "opt",
                "max_steps": 30,
            },
        },
    }
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    # 1. pysoftk-hpc run
    assert cli_main(["run", "--config", str(cfg_path)]) == 0
    stats = summarize_database(raw_db)
    assert stats["ok"] == 2
    assert stats["shards"] == 2

    # 2. pysoftk-hpc status
    capsys.readouterr()
    assert cli_main(["status", str(raw_db)]) == 0
    status_json = json.loads(capsys.readouterr().out)
    assert status_json["ok"] == 2

    # 3. pysoftk-hpc compact
    assert cli_main(["compact", str(raw_db), str(compacted_db), "--rows-per-shard", "10"]) == 0
    assert summarize_database(compacted_db)["shards"] == 1

    # 4. pysoftk-hpc export
    assert cli_main(["export", str(compacted_db), "--out", str(xyz_out), "--format", "extxyz"]) == 0
    frames = ase_read(str(xyz_out), index=":")
    assert len(frames) == 2
