from __future__ import annotations

from typing import Any

import pyarrow as pa

GEOMETRY_SCHEMA = pa.schema(
    [
        # Identity & execution status
        ("mol_id", pa.string()),
        ("smiles", pa.string()),
        ("status", pa.string()),  # "ok" | "failed"
        ("engine", pa.string()),
        ("pre_relax_engine", pa.string()),
        ("method", pa.string()),
        ("basis", pa.string()),
        ("converged", pa.bool_()),
        ("opt_steps", pa.int32()),
        # Energetics & electronic properties
        ("energy_ev", pa.float64()),
        ("energy_hartree", pa.float64()),
        ("homo_ev", pa.float64()),
        ("lumo_ev", pa.float64()),
        ("dipole_debye", pa.float64()),
        # ASE coordinate payload (flat N*3 float64 in Angstrom)
        ("n_atoms", pa.int32()),
        ("atomic_numbers", pa.list_(pa.int16())),
        ("positions", pa.list_(pa.float64())),
        ("forces", pa.list_(pa.float64())),  # optional flat N*3 eV/A
        ("cell", pa.list_(pa.float64())),    # optional flat 3*3 A
        # Optional lossless bond topology for direct OpenMM / RDKit MD handoff
        ("formal_charges", pa.list_(pa.int8())),
        ("bonds", pa.list_(pa.int32())),     # flat [i0, j0, bond_type0, ...]
        # Provenance & diagnostics
        ("pysoftk_version", pa.string()),
        ("wall_s", pa.float32()),
        ("node", pa.string()),
        ("error", pa.string()),
    ]
)

SCHEMA_FIELDS = tuple(GEOMETRY_SCHEMA.names)
_SCHEMA_FIELD_SET = frozenset(SCHEMA_FIELDS)


def build_record(**fields: Any) -> dict[str, Any]:
    """Create a schema-aligned dictionary with None defaults for omitted optional columns."""
    unknown = set(fields) - _SCHEMA_FIELD_SET
    if unknown:
        raise KeyError(f"Unknown GEOMETRY_SCHEMA fields: {sorted(unknown)}")
    record = {key: None for key in SCHEMA_FIELDS}
    record.update(fields)
    return record
