from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from .base import (
    HARTREE_BOHR_TO_EV_ANG,
    HARTREE_TO_EV,
    EngineResult,
    get_worker_threads,
    isolated_scratch,
)


def _extract_homo_lumo_ev(mo_energy: Any, mo_occ: Any) -> tuple[float | None, float | None]:
    """Extract HOMO and LUMO energies (eV) for both closed-shell (RKS) and open-shell (UKS)."""
    if isinstance(mo_energy, (tuple, list)) or getattr(mo_energy, "ndim", 1) == 2:
        homos: list[float] = []
        lumos: list[float] = []
        for e_spin, occ_spin in zip(mo_energy, mo_occ):
            e_arr = np.asarray(e_spin, dtype=np.float64)
            occ_arr = np.asarray(occ_spin, dtype=np.float64)
            occ_e = e_arr[occ_arr > 0.5]
            virt_e = e_arr[occ_arr <= 0.5]
            if occ_e.size > 0:
                homos.append(float(np.max(occ_e)))
            if virt_e.size > 0:
                lumos.append(float(np.min(virt_e)))
        homo_ev = max(homos) * HARTREE_TO_EV if homos else None
        lumo_ev = min(lumos) * HARTREE_TO_EV if lumos else None
        return homo_ev, lumo_ev

    e_arr = np.asarray(mo_energy, dtype=np.float64)
    occ_arr = np.asarray(mo_occ, dtype=np.float64)
    occ_e = e_arr[occ_arr > 0.5]
    virt_e = e_arr[occ_arr <= 0.5]
    homo_ev = float(np.max(occ_e)) * HARTREE_TO_EV if occ_e.size > 0 else None
    lumo_ev = float(np.min(virt_e)) * HARTREE_TO_EV if virt_e.size > 0 else None
    return homo_ev, lumo_ev


def _build_mf(mol: Any, cfg: dict[str, Any], use_gpu: bool):
    from pyscf import dft

    xc = str(cfg.get("xc", "B3LYP"))
    density_fit = bool(cfg.get("density_fit", True))
    auxbasis = cfg.get("auxbasis")
    spin = int(cfg.get("spin", 0))

    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf.xc = xc
    mf.conv_tol = float(cfg.get("conv_tol", 1e-8))
    mf.max_cycle = int(cfg.get("max_cycle", 100))

    if density_fit:
        mf = mf.density_fit(auxbasis=auxbasis) if auxbasis else mf.density_fit()

    if use_gpu:
        mf = mf.to_gpu()

    return mf


def run_pyscf_engine(atoms: Atoms, params: dict[str, Any] | None = None) -> EngineResult:
    """Run PySCF (or GPU4PySCF) DFT single-point or geometry optimization."""
    try:
        from pyscf import gto, lib
    except ImportError as exc:
        raise ImportError(
            "PySCF is not installed. Install with `pip install 'pysoftk-hpc[pyscf]'`."
        ) from exc

    cfg = dict(params or {})
    mode = str(cfg.get("mode", "sp")).lower().strip()
    if mode not in {"sp", "opt"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'sp' or 'opt'.")

    xc = str(cfg.get("xc", "B3LYP"))
    basis = str(cfg.get("basis", "def2-SVP"))
    charge = int(cfg.get("charge", 0))
    spin = int(cfg.get("spin", 0))
    max_memory_mb = int(cfg.get("max_memory_mb", 4000))
    include_forces = bool(cfg.get("include_forces", False))
    use_gpu = bool(cfg.get("use_gpu", False))
    n_threads = get_worker_threads(cfg.get("n_threads"))

    work_atoms = atoms.copy()
    prev_tmpdir = lib.param.TMPDIR

    with isolated_scratch(prefix="pyscf_", base_dir=cfg.get("scratch_dir")) as scratch:
        lib.param.TMPDIR = str(scratch)
        lib.num_threads(n_threads)
        try:
            geom = [
                (sym, (float(x), float(y), float(z)))
                for sym, (x, y, z) in zip(
                    work_atoms.get_chemical_symbols(), work_atoms.get_positions()
                )
            ]
            mol = gto.M(
                atom=geom,
                basis=basis,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                symmetry=False,
                max_memory=max_memory_mb,
                verbose=int(cfg.get("verbose", 0)),
            )

            mf = _build_mf(mol, cfg, use_gpu=use_gpu)
            opt_steps: int | None = None

            if mode == "opt":
                try:
                    from pyscf.geomopt.geometric_solver import optimize
                except ImportError as exc:
                    raise ImportError(
                        "PySCF geometry optimization requires `geometric`. "
                        "Install with `pip install geometric`."
                    ) from exc

                max_steps = int(cfg.get("max_steps", 100))
                conv_params = dict(cfg.get("conv_params", {}))
                mol_eq = optimize(mf, maxsteps=max_steps, **conv_params)
                work_atoms.set_positions(
                    np.asarray(mol_eq.atom_coords(unit="Angstrom"), dtype=np.float64)
                )
                mf = _build_mf(mol_eq, cfg, use_gpu=use_gpu)

            energy_ha = float(mf.kernel())
            converged = bool(mf.converged)

            mo_energy = mf.mo_energy.get() if hasattr(mf.mo_energy, "get") else mf.mo_energy
            mo_occ = mf.mo_occ.get() if hasattr(mf.mo_occ, "get") else mf.mo_occ
            homo_ev, lumo_ev = _extract_homo_lumo_ev(mo_energy, mo_occ)

            dipole_debye: float | None = None
            try:
                dip_vec = mf.dip_moment(unit="Debye", verbose=0)
                if hasattr(dip_vec, "get"):
                    dip_vec = dip_vec.get()
                dipole_debye = float(np.linalg.norm(np.asarray(dip_vec, dtype=np.float64)))
            except Exception:
                dipole_debye = None

            forces: np.ndarray | None = None
            if include_forces:
                grad = mf.nuc_grad_method().kernel()
                if hasattr(grad, "get"):
                    grad = grad.get()
                forces = -np.asarray(grad, dtype=np.float64) * HARTREE_BOHR_TO_EV_ANG

        finally:
            lib.param.TMPDIR = prev_tmpdir

    result = EngineResult(
        atoms=work_atoms,
        energy_ev=energy_ha * HARTREE_TO_EV,
        energy_hartree=energy_ha,
        method=xc,
        basis=basis,
        converged=converged,
        opt_steps=opt_steps,
        homo_ev=homo_ev,
        lumo_ev=lumo_ev,
        dipole_debye=dipole_debye,
        forces=forces,
    )
    result.attach_singlepoint()
    return result
