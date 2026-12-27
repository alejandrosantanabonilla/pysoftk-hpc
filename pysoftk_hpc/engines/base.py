from __future__ import annotations

import os
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_BOHR_TO_EV_ANG = HARTREE_TO_EV / BOHR_TO_ANGSTROM
AU_TO_DEBYE = 2.541746473


@dataclass
class EngineResult:
    """Normalized output returned by every calculation engine."""

    atoms: Atoms
    energy_ev: float
    energy_hartree: float | None = None
    method: str | None = None
    basis: str | None = None
    converged: bool = True
    opt_steps: int | None = None
    homo_ev: float | None = None
    lumo_ev: float | None = None
    dipole_debye: float | None = None
    forces: np.ndarray | None = None  # shape (N, 3) in eV/A

    def attach_singlepoint(self) -> Atoms:
        """Replace any heavy backend calculator with a lightweight SinglePointCalculator."""
        results: dict[str, Any] = {"energy": float(self.energy_ev)}
        if self.forces is not None:
            results["forces"] = np.asarray(self.forces, dtype=np.float64)
        self.atoms.calc = SinglePointCalculator(self.atoms, **results)
        return self.atoms

    def to_record_fields(self) -> dict[str, Any]:
        """Return fields matching GEOMETRY_SCHEMA (excluding geometry & worker metadata)."""
        return {
            "method": self.method,
            "basis": self.basis,
            "converged": bool(self.converged),
            "opt_steps": int(self.opt_steps) if self.opt_steps is not None else None,
            "energy_ev": float(self.energy_ev),
            "energy_hartree": (
                float(self.energy_hartree) if self.energy_hartree is not None else None
            ),
            "homo_ev": float(self.homo_ev) if self.homo_ev is not None else None,
            "lumo_ev": float(self.lumo_ev) if self.lumo_ev is not None else None,
            "dipole_debye": float(self.dipole_debye) if self.dipole_debye is not None else None,
        }


class EngineCallable(Protocol):
    def __call__(self, atoms: Atoms, params: dict[str, Any]) -> EngineResult: ...


def get_worker_threads(explicit_threads: int | None = None) -> int:
    """Resolve OpenMP thread count for the current MPI rank/worker."""
    if explicit_threads is not None:
        return max(1, int(explicit_threads))
    for env_var in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        val = os.environ.get(env_var)
        if val and val.isdigit():
            return max(1, int(val))
    return 1


@contextmanager
def isolated_scratch(
    prefix: str = "pysoftk_hpc_",
    base_dir: str | Path | None = None,
) -> Iterator[Path]:
    """Create a per-task scratch directory on node-local storage and clean it up on exit."""
    root = (
        str(base_dir)
        if base_dir is not None
        else (
            os.environ.get("PYSOFTK_HPC_SCRATCH")
            or os.environ.get("SLURM_TMPDIR")
            or os.environ.get("TMPDIR")
            or tempfile.gettempdir()
        )
    )
    Path(root).mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}p{os.getpid()}_{uuid.uuid4().hex[:8]}_"
    with tempfile.TemporaryDirectory(prefix=tag, dir=root) as tmpdir:
        yield Path(tmpdir)
