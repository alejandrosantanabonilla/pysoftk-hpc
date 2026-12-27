from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from rdkit import Chem


def pack_geometry(
    atoms: Atoms,
    rdkit_mol: Chem.Mol | None = None,
    include_forces: bool = False,
) -> dict[str, Any]:
    """Serialize ASE Atoms (and optional RDKit bond topology) into Parquet-ready lists."""
    pos = np.asarray(atoms.get_positions(), dtype=np.float64).ravel()
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int16)

    forces = None
    if include_forces and atoms.calc is not None and "forces" in atoms.calc.results:
        forces = np.asarray(atoms.calc.results["forces"], dtype=np.float64).ravel().tolist()

    cell = None
    if atoms.pbc.any():
        cell = np.asarray(atoms.get_cell().array, dtype=np.float64).ravel().tolist()

    formal_charges = None
    bonds = None
    if rdkit_mol is not None:
        if rdkit_mol.GetNumAtoms() != len(atoms):
            raise ValueError(
                f"Atom count mismatch: ASE Atoms ({len(atoms)}) != RDKit Mol ({rdkit_mol.GetNumAtoms()})."
            )
        formal_charges = [int(a.GetFormalCharge()) for a in rdkit_mol.GetAtoms()]
        bond_flat: list[int] = []
        for bond in rdkit_mol.GetBonds():
            bond_flat.extend(
                [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), int(bond.GetBondType())]
            )
        bonds = bond_flat

    return {
        "n_atoms": int(len(atoms)),
        "atomic_numbers": z.tolist(),
        "positions": pos.tolist(),
        "forces": forces,
        "cell": cell,
        "formal_charges": formal_charges,
        "bonds": bonds,
    }


def row_to_atoms(row: dict[str, Any], attach_results: bool = False) -> Atoms:
    """Reconstruct an ASE Atoms object directly from a Parquet record."""
    if row.get("positions") is None or row.get("atomic_numbers") is None:
        raise ValueError(f"Record '{row.get('mol_id')}' does not contain coordinate data.")

    n = int(row["n_atoms"])
    numbers = np.asarray(row["atomic_numbers"], dtype=np.int32)
    positions = np.asarray(row["positions"], dtype=np.float64).reshape(n, 3)

    atoms = Atoms(numbers=numbers, positions=positions)
    if row.get("cell") is not None:
        atoms.set_cell(np.asarray(row["cell"], dtype=np.float64).reshape(3, 3))
        atoms.set_pbc(True)

    # Preserve key metadata in atoms.info for extxyz export and downstream analysis
    for key in ("mol_id", "smiles", "engine", "method", "basis", "energy_ev", "energy_hartree"):
        if row.get(key) is not None:
            atoms.info[key] = row[key]

    if attach_results:
        calc_results: dict[str, Any] = {}
        if row.get("energy_ev") is not None:
            calc_results["energy"] = float(row["energy_ev"])
        if row.get("forces") is not None:
            calc_results["forces"] = np.asarray(row["forces"], dtype=np.float64).reshape(n, 3)
        if calc_results:
            atoms.calc = SinglePointCalculator(atoms, **calc_results)

    return atoms


def row_to_rdkit_mol(row: dict[str, Any]) -> Chem.Mol:
    """Reconstruct a 3D RDKit Mol with exact bond orders (ready for PySoftK OpenMM MD)."""
    if row.get("positions") is None or row.get("atomic_numbers") is None:
        raise ValueError(f"Record '{row.get('mol_id')}' does not contain coordinate data.")

    n = int(row["n_atoms"])
    numbers = row["atomic_numbers"]
    positions = np.asarray(row["positions"], dtype=np.float64).reshape(n, 3)
    charges = row.get("formal_charges") or [0] * n

    rw = Chem.RWMol()
    for z, q in zip(numbers, charges):
        atom = Chem.Atom(int(z))
        atom.SetFormalCharge(int(q))
        rw.AddAtom(atom)

    bonds = row.get("bonds")
    if bonds:
        for k in range(0, len(bonds), 3):
            i, j, btype = int(bonds[k]), int(bonds[k + 1]), int(bonds[k + 2])
            rw.AddBond(i, j, Chem.BondType.values[btype])

    mol = rw.GetMol()
    conf = Chem.Conformer(n)
    for idx, (x, y, z_coord) in enumerate(positions):
        conf.SetAtomPosition(idx, (float(x), float(y), float(z_coord)))
    mol.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(mol, catchErrors=True)

    if row.get("mol_id") is not None:
        mol.SetProp("_Name", str(row["mol_id"]))
    for key in ("smiles", "engine", "method", "basis", "energy_ev", "energy_hartree", "homo_ev", "lumo_ev"):
        if row.get(key) is not None:
            mol.SetProp(key, str(row[key]))

    return mol
