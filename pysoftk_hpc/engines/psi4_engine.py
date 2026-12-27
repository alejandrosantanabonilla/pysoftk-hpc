from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from .base import (
    AU_TO_DEBYE,
    BOHR_TO_ANGSTROM,
    HARTREE_BOHR_TO_EV_ANG,
    HARTREE_TO_EV,
    EngineResult,
    get_worker_threads,
    isolated_scratch,
)


def _split_method_basis(method_spec: str, explicit_basis: str | None) -> tuple[str, str | None]:
    if explicit_basis:
        return method_spec, explicit_basis
    if "/" in method_spec:
        method, basis = method_spec.split("/", 1)
        return method.strip(), basis.strip()
    return method_spec.strip(), None


def _extract_psi4_homo_lumo_ev(wfn: Any) -> tuple[float | None, float | None]:
    """Extract HOMO/LUMO (eV) from a Psi4 Wavefunction object."""
    try:
        eps_a = np.asarray(wfn.epsilon_a().np, dtype=np.float64)
        n_alpha = int(wfn.nalpha())
        homos: list[float] = []
        lumos: list[float] = []

        if n_alpha > 0 and n_alpha <= eps_a.size:
            homos.append(float(eps_a[n_alpha - 1]))
        if n_alpha < eps_a.size:
            lumos.append(float(eps_a[n_alpha]))

        if not wfn.same_a_b_orbs():
            eps_b = np.asarray(wfn.epsilon_b().np, dtype=np.float64)
            n_beta = int(wfn.nbeta())
            if n_beta > 0 and n_beta <= eps_b.size:
                homos.append(float(eps_b[n_beta - 1]))
            if n_beta < eps_b.size:
                lumos.append(float(eps_b[n_beta]))

        homo_ev = max(homos) * HARTREE_TO_EV if homos else None
        lumo_ev = min(lumos) * HARTREE_TO_EV if lumos else None
        return homo_ev, lumo_ev
    except Exception:
        return None, None


def _extract_psi4_dipole_debye(psi4_mod: Any, wfn: Any) -> float | None:
    """Extract dipole magnitude in Debye from Psi4 (modern Psi4 stores dipoles in a.u.)."""
    for name in ("CURRENT DIPOLE", "SCF DIPOLE"):
        for getter in (wfn.variable, psi4_mod.variable):
            try:
                val = getter(name)
                arr = np.asarray(val, dtype=np.float64).ravel()
                if arr.size == 3:
                    return float(np.linalg.norm(arr) * AU_TO_DEBYE)
            except Exception:
                continue
    return None


def run_psi4_engine(atoms: Atoms, params: dict[str, Any] | None = None) -> EngineResult:
    """Run Psi4 single-point, gradient, or geometry optimization inside isolated scratch."""
    try:
        import psi4
    except ImportError as exc:
        raise ImportError(
            "Psi4 is not installed. Install Psi4 via conda-forge or load your HPC Psi4 module."
        ) from exc

    cfg = dict(params or {})
    mode = str(cfg.get("mode", "sp")).lower().strip()
    if mode not in {"sp", "opt"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'sp' or 'opt'.")

    method_spec = str(cfg.get("method", "wb97x-d/def2-svp"))
    explicit_basis = cfg.get("basis")
    method_name, basis_name = _split_method_basis(method_spec, explicit_basis)
    call_spec = f"{method_name}/{basis_name}" if (explicit_basis and "/" not in method_spec) else method_spec

    charge = int(cfg.get("charge", 0))
    if "multiplicity" in cfg:
        multiplicity = int(cfg["multiplicity"])
    else:
        multiplicity = int(cfg.get("spin", 0)) + 1

    memory = str(cfg.get("memory", "4 GB"))
    include_forces = bool(cfg.get("include_forces", False))
    n_threads = get_worker_threads(cfg.get("n_threads"))

    work_atoms = atoms.copy()

    with isolated_scratch(prefix="psi4_", base_dir=cfg.get("scratch_dir")) as scratch:
        io_mgr = psi4.core.IOManager.shared_object()
        prev_scratch = io_mgr.get_default_path()
        io_mgr.set_default_path(str(scratch))
        try:
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.core.be_quiet()
            psi4.set_num_threads(n_threads)
            psi4.set_memory(memory)

            options: dict[str, Any] = {
                "scf_type": "df",
                "reference": "rhf" if multiplicity == 1 else "uks",
            }
            if mode == "opt" and "max_steps" in cfg:
                options["geom_maxiter"] = int(cfg["max_steps"])
            if cfg.get("options"):
                options.update(cfg["options"])
            psi4.set_options(options)

            xyz_lines = [
                f"{sym} {x:.10f} {y:.10f} {z:.10f}"
                for sym, (x, y, z) in zip(
                    work_atoms.get_chemical_symbols(), work_atoms.get_positions()
                )
            ]
            mol_str = (
                f"{charge} {multiplicity}\n"
                + "\n".join(xyz_lines)
                + "\nunits angstrom\nsymmetry c1\nno_reorient\nno_com\n"
            )
            mol = psi4.geometry(mol_str)

            forces: np.ndarray | None = None
            if mode == "opt":
                energy_ha, wfn = psi4.optimize(call_spec, molecule=mol, return_wfn=True)
                energy_ha = float(energy_ha)
                coords_ang = np.asarray(mol.geometry().np, dtype=np.float64) * BOHR_TO_ANGSTROM
                work_atoms.set_positions(coords_ang)
                if include_forces:
                    grad_mat, wfn = psi4.gradient(call_spec, molecule=mol, return_wfn=True)
                    forces = -np.asarray(grad_mat.np, dtype=np.float64) * HARTREE_BOHR_TO_EV_ANG
            elif include_forces:
                grad_mat, wfn = psi4.gradient(call_spec, molecule=mol, return_wfn=True)
                energy_ha = float(wfn.energy())
                forces = -np.asarray(grad_mat.np, dtype=np.float64) * HARTREE_BOHR_TO_EV_ANG
            else:
                energy_ha, wfn = psi4.energy(call_spec, molecule=mol, return_wfn=True)
                energy_ha = float(energy_ha)

            homo_ev, lumo_ev = _extract_psi4_homo_lumo_ev(wfn)
            dipole_debye = _extract_psi4_dipole_debye(psi4, wfn)

        finally:
            psi4.core.clean()
            psi4.core.clean_options()
            io_mgr.set_default_path(prev_scratch)

    result = EngineResult(
        atoms=work_atoms,
        energy_ev=energy_ha * HARTREE_TO_EV,
        energy_hartree=energy_ha,
        method=method_name,
        basis=basis_name,
        converged=True,
        opt_steps=None,
        homo_ev=homo_ev,
        lumo_ev=lumo_ev,
        dipole_debye=dipole_debye,
        forces=forces,
    )
    result.attach_singlepoint()
    return result
