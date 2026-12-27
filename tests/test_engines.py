from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

from pysoftk_hpc.engines import (
    EngineResult,
    get_worker_threads,
    isolated_scratch,
    list_engines,
    register_engine,
    run_engine,
)
from pysoftk_hpc.storage import build_record, pack_geometry


def _make_water():
    atoms = Atoms(
        "OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.757, 0.586],
            [0.0, -0.757, 0.586],
        ],
    )
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return atoms, mol


def test_registry_and_custom_engine():
    names = list_engines()
    for expected in ("openmm", "gfnff", "tblite", "pyscf", "psi4"):
        assert expected in names

    with pytest.raises(KeyError, match="Unknown engine"):
        run_engine("nonexistent_engine", Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]))

    def dummy_engine(atoms, params):
        res = EngineResult(
            atoms=atoms.copy(),
            energy_ev=-10.0,
            energy_hartree=-0.367,
            method="dummy",
            basis="none",
            forces=np.zeros((len(atoms), 3)),
        )
        res.attach_singlepoint()
        return res

    register_engine("dummy_test", dummy_engine, overwrite=True)
    atoms, _ = _make_water()
    res = run_engine("dummy_test", atoms, {})
    rec = build_record(mol_id="w1", status="ok", engine="dummy_test", **res.to_record_fields(), **pack_geometry(res.atoms, include_forces=True))
    assert rec["energy_ev"] == pytest.approx(-10.0)
    assert len(rec["forces"]) == 9


def test_scratch_isolation_and_threads(monkeypatch, tmp_path):
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert get_worker_threads() == 6
    assert get_worker_threads(2) == 2

    created: Path | None = None
    with isolated_scratch(prefix="unit_", base_dir=tmp_path) as scratch:
        created = scratch
        assert scratch.exists()
        assert scratch.parent == tmp_path
        (scratch / "temp.dat").write_text("ok")

    assert created is not None and not created.exists()


@pytest.mark.parametrize("engine_name", ["openmm", "gfnff", "tblite"])
def test_native_pysoftk_engines(engine_name):
    pytest.importorskip(engine_name)
    atoms, mol = _make_water()
    params = {"mode": "opt", "max_steps": 30, "include_forces": True}
    if engine_name == "openmm":
        params["rdkit_mol"] = mol

    res = run_engine(engine_name, atoms, params)
    assert np.isfinite(res.energy_ev)
    assert res.forces is not None and res.forces.shape == (3, 3)

    geom = pack_geometry(res.atoms, include_forces=True)
    assert geom["n_atoms"] == 3
    assert len(geom["forces"]) == 9


def test_pyscf_single_point_if_installed():
    pytest.importorskip("pyscf")
    atoms, _ = _make_water()
    res = run_engine(
        "pyscf",
        atoms,
        {"mode": "sp", "xc": "PBE", "basis": "sto-3g", "include_forces": True},
    )
    assert res.converged
    assert res.energy_hartree is not None and res.energy_hartree < -70.0
    assert res.homo_ev is not None and res.lumo_ev is not None
    assert res.dipole_debye is not None and res.dipole_debye > 0.0
    assert res.forces is not None and res.forces.shape == (3, 3)


def test_psi4_single_point_if_installed():
    pytest.importorskip("psi4")
    atoms, _ = _make_water()
    res = run_engine(
        "psi4",
        atoms,
        {"mode": "sp", "method": "pbe/sto-3g", "memory": "1 GB", "include_forces": True},
    )
    assert res.converged
    assert res.energy_hartree is not None and res.energy_hartree < -70.0
    assert res.forces is not None and res.forces.shape == (3, 3)

def test_pyscf_geometry_optimization_if_installed():
    pytest.importorskip("pyscf")
    pytest.importorskip("geometric")
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]])
    res = run_engine(
        "pyscf",
        h2,
        {"mode": "opt", "xc": "PBE", "basis": "sto-3g", "max_steps": 25, "include_forces": True},
    )
    assert res.converged
    bond_len = float(np.linalg.norm(res.atoms.positions[1] - res.atoms.positions[0]))
    assert 0.65 < bond_len < 0.85
    assert res.forces is not None and res.forces.shape == (2, 3)


def test_psi4_geometry_optimization_if_installed():
    pytest.importorskip("psi4")
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]])
    res = run_engine(
        "psi4",
        h2,
        {"mode": "opt", "method": "pbe/sto-3g", "memory": "1 GB", "max_steps": 25, "include_forces": True},
    )
    assert res.converged
    bond_len = float(np.linalg.norm(res.atoms.positions[1] - res.atoms.positions[0]))
    assert 0.65 < bond_len < 0.85
    assert res.forces is not None and res.forces.shape == (2, 3)
