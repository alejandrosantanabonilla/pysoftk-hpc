from __future__ import annotations

from importlib import metadata
from typing import Any

from ase import Atoms

from .base import EngineCallable, EngineResult
from .psi4_engine import run_psi4_engine
from .pyscf_engine import run_pyscf_engine
from .pysoftk_engine import run_gfnff_engine, run_openmm_engine, run_tblite_engine

_ENGINE_REGISTRY: dict[str, EngineCallable] = {
    "openmm": run_openmm_engine,
    "pysoftk_openmm": run_openmm_engine,
    "gfnff": run_gfnff_engine,
    "pysoftk_gfnff": run_gfnff_engine,
    "tblite": run_tblite_engine,
    "pysoftk_tblite": run_tblite_engine,
    "pyscf": run_pyscf_engine,
    "psi4": run_psi4_engine,
}
_PLUGINS_LOADED = False


def _load_entrypoint_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    try:
        eps = metadata.entry_points(group="pysoftk_hpc.engines")
    except TypeError:
        eps = metadata.entry_points().get("pysoftk_hpc.engines", [])
    for ep in eps:
        key = ep.name.lower().strip()
        if key not in _ENGINE_REGISTRY:
            _ENGINE_REGISTRY[key] = ep.load()


def register_engine(name: str, engine_fn: EngineCallable, overwrite: bool = False) -> None:
    """Register a custom engine callable under `name`."""
    key = name.lower().strip()
    if not overwrite and key in _ENGINE_REGISTRY:
        raise ValueError(f"Engine '{key}' is already registered. Pass overwrite=True to replace it.")
    _ENGINE_REGISTRY[key] = engine_fn


def list_engines() -> list[str]:
    """Return sorted list of available engine identifiers."""
    _load_entrypoint_plugins()
    return sorted(_ENGINE_REGISTRY.keys())


def get_engine(name: str) -> EngineCallable:
    """Look up an engine callable by name."""
    _load_entrypoint_plugins()
    key = name.lower().strip()
    if key not in _ENGINE_REGISTRY:
        available = ", ".join(sorted(_ENGINE_REGISTRY))
        raise KeyError(f"Unknown engine '{name}'. Available engines: {available}")
    return _ENGINE_REGISTRY[key]


def run_engine(
    engine_name: str,
    atoms: Atoms,
    params: dict[str, Any] | None = None,
) -> EngineResult:
    """Dispatch `atoms` and `params` to the requested engine."""
    fn = get_engine(engine_name)
    return fn(atoms, params or {})
