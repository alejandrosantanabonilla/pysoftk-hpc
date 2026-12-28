from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

from pysoftk_hpc.storage import (
    load_completed_ids,
    query_table,
    row_to_atoms,
    row_to_rdkit_mol,
    summarize_database,
)

def _pick_test_engine() -> dict:
    """Return engine config for the first installed backend (fast enough for 4-rank CI)."""
    for mod_name, engine_name in (
        ("gfnff", "gfnff"),
        ("tblite", "tblite"),
        ("openmm", "openmm"),
    ):
        if importlib.util.find_spec(mod_name) is not None:
            return {
                "engine": engine_name,
                "mode": "opt",
                "max_steps": 25,
                "include_forces": True,
            }
    if importlib.util.find_spec("pyscf") is not None:
        return {
            "engine": "pyscf",
            "mode": "sp",
            "xc": "PBE",
            "basis": "sto-3g",
            "include_forces": True,
        }
    if importlib.util.find_spec("psi4") is not None:
        return {
            "engine": "psi4",
            "mode": "sp",
            "method": "pbe/sto-3g",
            "memory": "1 GB",
            "include_forces": True,
        }
    pytest.skip("No supported engine (gfnff, tblite, openmm, pyscf, psi4) is installed.")

def _find_mpi_launcher() -> list[str]:
    """Locate mpirun/mpiexec and add --oversubscribe automatically for OpenMPI."""
    exe = shutil.which("mpirun") or shutil.which("mpiexec")
    if exe is None:
        pytest.skip("Neither mpirun nor mpiexec was found on PATH.")

    cmd = [exe]
    try:
        ver = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        banner = (ver.stdout + ver.stderr).lower()
        if "open mpi" in banner or "open-rte" in banner or "prterun" in banner:
            cmd.append("--oversubscribe")
    except Exception:
        pass
    return cmd


def _run_mpi_cli(mpi_cmd: list[str], config_path, n_ranks: int = 4) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    cmd = [
        *mpi_cmd,
        "-np",
        str(n_ranks),
        sys.executable,
        "-m",
        "pysoftk_hpc.cli",
        "run",
        "--config",
        str(config_path),
        "--backend",
        "mpi",
    ]
    try:
        return subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        pytest.fail(f"MPI command timed out after {exc.timeout}s.\n--- STDOUT ---\n{out}\n--- STDERR ---\n{err}")

def _pick_test_engine() -> dict:
    """Return engine config for the first installed backend (fast enough for 4-rank CI)."""
    for mod_name, engine_name in (
        ("gfnff", "gfnff"),
        ("tblite", "tblite"),
        ("openmm", "openmm"),
    ):
        if importlib.util.find_spec(mod_name) is not None:
            return {
                "engine": engine_name,
                "mode": "opt",
                "max_steps": 25,
                "include_forces": True,
            }
    if importlib.util.find_spec("pyscf") is not None:
        return {
            "engine": "pyscf",
            "mode": "sp",
            "xc": "PBE",
            "basis": "sto-3g",
            "include_forces": True,
        }
    if importlib.util.find_spec("psi4") is not None:
        return {
            "engine": "psi4",
            "mode": "sp",
            "method": "pbe/sto-3g",
            "memory": "1 GB",
            "include_forces": True,
        }
    pytest.skip("No supported engine (gfnff, tblite, openmm, pyscf, psi4) is installed.")


def test_dask_mpi_end_to_end_and_resume(tmp_path):
    pytest.importorskip("mpi4py")
    pytest.importorskip("dask_mpi")

    mpi_cmd = _find_mpi_launcher()
    primary_cfg = _pick_test_engine()

    csv_file = tmp_path / "smoke_mols.csv"
    csv_file.write_text(
        "mol_id,smiles\n"
        "water,O\n"
        "methane,C\n"
        "ethanol,CCO\n",
        encoding="utf-8",
    )

    db_dir = tmp_path / "mpi_db"
    cfg_path = tmp_path / "smoke_campaign.yaml"

    # Bind to loopback on Linux/macOS so local VPN/Docker NICs do not block Dask workers
    loopback = "lo" if sys.platform.startswith("linux") else ("lo0" if sys.platform == "darwin" else None)

    config = {
        "campaign_name": "mpi_smoke_test",
        "output_dir": str(db_dir),
        "execution": {
            "backend": "mpi",
            "threads_per_worker": 1,
            "interface": loopback,
            "protocol": "tcp",
            "nanny": False,
            "dashboard": False,
            "max_in_flight": 2,
            "shard_size": 2,
            "resume": True,
            "retry_failed": True,
            "log_every": 1,
        },
        "inputs": {
            "mode": "smiles",
            "path": str(csv_file),
        },
        "pipeline": {
            "store_topology": True,
            "primary": primary_cfg,
        },
    }
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    # 1. Initial 4-rank Dask-MPI run (1 scheduler + 1 client + 2 compute workers)
    res1 = _run_mpi_cli(mpi_cmd, cfg_path, n_ranks=4)
    assert res1.returncode == 0, f"MPI run 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

    stats = summarize_database(db_dir)
    assert stats["ok"] == 3
    assert stats["failed"] == 0
    assert stats["shards"] == 2
    assert load_completed_ids(db_dir) == {"water", "methane", "ethanol"}

    # Verify lossless ASE + forces + RDKit reconstruction from Parquet shards
    rows = query_table(db_dir).to_pylist()
    by_id = {r["mol_id"]: r for r in rows}
    ethanol_atoms = row_to_atoms(by_id["ethanol"], attach_results=True)
    ethanol_mol = row_to_rdkit_mol(by_id["ethanol"])
    assert len(ethanol_atoms) == 9
    assert ethanol_mol.GetNumAtoms() == 9
    assert ethanol_mol.GetNumBonds() == 8
    assert np.isfinite(ethanol_atoms.get_potential_energy())
    assert ethanol_atoms.get_forces().shape == (9, 3)

    # 2. Resume check: second MPI run should skip all 3 molecules and write zero new shards
    shards_before = sorted(db_dir.glob("shard_*.parquet"))
    res2 = _run_mpi_cli(mpi_cmd, cfg_path, n_ranks=4)
    assert res2.returncode == 0, f"MPI run 2 failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    shards_after = sorted(db_dir.glob("shard_*.parquet"))
    assert shards_after == shards_before


