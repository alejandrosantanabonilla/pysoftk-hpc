from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS

from .base import EV_TO_HARTREE, EngineResult

_CONTROL_KEYS = frozenset(
    {
        "backend",
        "mode",
        "fmax",
        "max_steps",
        "include_forces",
        "tolerance_kj_mol_nm",
        "rdkit_mol",
        "n_threads",
    }
)


def _run_pysoftk_backend(
    atoms: Atoms,
    backend: str,
    params: dict[str, Any] | None = None,
) -> EngineResult:
    """Execute OpenMM, GFN-FF, or TBLite via PySoftK 2.0 native calculators."""
    from pysoftk.calculators.factory import get_calculator

    cfg = dict(params or {})
    mode = str(cfg.get("mode", "opt")).lower().strip()
    if mode not in {"opt", "sp"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'opt' or 'sp'.")

    fmax = float(cfg.get("fmax", 0.05))
    max_steps = int(cfg.get("max_steps", 250))
    include_forces = bool(cfg.get("include_forces", False))
    tol_kj = float(cfg.get("tolerance_kj_mol_nm", 10.0))

    calc_kwargs = {k: v for k, v in cfg.items() if k not in _CONTROL_KEYS}
    work_atoms = atoms.copy()

    if backend == "openmm":
        rdkit_mol = cfg.get("rdkit_mol") or work_atoms.info.get("rdkit_mol")
        if rdkit_mol is not None and "mol" not in calc_kwargs:
            calc_kwargs["mol"] = rdkit_mol

    calc = get_calculator(backend, **calc_kwargs)
    work_atoms.calc = calc

    converged = True
    opt_steps: int | None = None

    if mode == "opt":
        if backend == "openmm" and hasattr(calc, "minimize_native"):
            calc.minimize_native(
                work_atoms,
                tolerance_kj_mol_nm=tol_kj,
                max_iterations=max_steps,
            )
            opt_steps = None
            converged = True
        else:
            opt = LBFGS(work_atoms, logfile=None)
            converged = bool(opt.run(fmax=fmax, steps=max_steps))
            opt_steps = int(opt.nsteps)

    energy_ev = float(work_atoms.get_potential_energy())
    forces = (
        np.asarray(work_atoms.get_forces(), dtype=np.float64)
        if include_forces
        else None
    )

    if backend == "openmm":
        method_label = str(getattr(calc, "active_forcefield", calc_kwargs.get("forcefield", "mmff94")))
    elif backend == "tblite":
        method_label = str(calc_kwargs.get("method", "GFN2-xTB"))
    else:
        method_label = "GFN-FF"

    result = EngineResult(
        atoms=work_atoms,
        energy_ev=energy_ev,
        energy_hartree=energy_ev * EV_TO_HARTREE,
        method=method_label,
        basis=None,
        converged=converged,
        opt_steps=opt_steps,
        forces=forces,
    )
    result.attach_singlepoint()
    return result


def run_openmm_engine(atoms: Atoms, params: dict[str, Any] | None = None) -> EngineResult:
    return _run_pysoftk_backend(atoms, "openmm", params)


def run_gfnff_engine(atoms: Atoms, params: dict[str, Any] | None = None) -> EngineResult:
    return _run_pysoftk_backend(atoms, "gfnff", params)


def run_tblite_engine(atoms: Atoms, params: dict[str, Any] | None = None) -> EngineResult:
    return _run_pysoftk_backend(atoms, "tblite", params)
