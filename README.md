# PySoftK-hpc

[![CI](https://github.com/alejandrosantanabonilla/pysoftk-hpc/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandrosantanabonilla/pysoftk-hpc/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

**High-throughput, fault-tolerant molecular and polymer screening for HPC clusters.**

`pysoftk-hpc` orchestrates large-scale atomistic and quantum-chemical campaigns across MPI allocations using `dask-mpi`, executes calculations through a unified multi-engine registry (**PySoftK 2.0**, **PySCF**, **Psi4**, and custom calculators), and writes lossless molecular geometries, energies, forces, and RDKit topologies directly into sharded **Apache Parquet** datasets.

---

## Key Features

* **Distributed `dask-mpi` Orchestration:** Scales from a local workstation (`--backend local`) to multi-node SLURM allocations (`--backend mpi`) with bounded sliding-window submission (`max_in_flight`) to keep scheduler memory constant.
* **Pluggable Multi-Fidelity Engines:** Built-in support for native PySoftK 2.0 calculators (`gfnff`, `tblite`, `openmm`) and quantum chemistry backends (`pyscf` + `geomeTRIC`, `psi4`), with isolated per-task scratch directories and strict thread pinning (`OMP_NUM_THREADS=1`).
* **HPC-Friendly Sharded Parquet Storage:** Prevents parallel filesystem (Lustre/GPFS) metadata bottlenecks by flushing results in configurable Parquet shards (`shard_size`) with lossless reconstruction into ASE `Atoms` (including energies and forces) and RDKit `Mol` objects.
* **Idempotent Checkpoint & Resume:** Re-running an interrupted campaign automatically skips completed `mol_id` entries (`resume: true`) and optionally retries failed tasks (`retry_failed: true`).
* **Multi-Stage Campaign Chaining:** Feed SMILES CSVs, multi-frame XYZ trajectories, PySoftK polymer generators, or Stage-1 Parquet databases directly into Stage-2 higher-fidelity workflows.

---

## Architecture

```text
Inputs (SMILES / XYZ / PySoftK Builders / Stage-1 Parquet)
        │
        ▼
  pysoftk-hpc CLI & Runner (Local or Dask-MPI Sliding Window)
        │
        ├──► Rank-Isolated Workers ──► Engine Registry (GFN-FF | TBLite | OpenMM | PySCF | Psi4)
        │
        ▼
  Sharded Apache Parquet Sink (Geometries + Forces + RDKit Topology + Metadata)
```

---

## Installation

### Core + PySCF + MPI (pip / Ubuntu)

Ensure a system MPI implementation (`openmpi-bin`, `libopenmpi-dev`, or your cluster's MPI module) is available before installing `mpi4py`.

```bash
pip install "numpy<2.4" pyarrow pyyaml ase rdkit "dask[distributed]" dask-mpi mpi4py
pip install pyscf geometric
pip install -e .
```

> **Note:** `numpy<2.4` is currently required when computing analytical gradients or geometry optimizations with PySCF.

### Psi4 / Conda-Forge Stack (Recommended for HPC & Psi4/OpenMM/TBLite)

```bash
micromamba create -n pysoftk-hpc -c conda-forge \
  python=3.12 psi4 rdkit ase pyarrow pyyaml \
  dask distributed dask-mpi mpi4py openmpi pytest

micromamba activate pysoftk-hpc
pip install -e . --no-deps
```

---

## Quickstart

### 1. Define a Campaign (`configs/example_campaign.yaml`)

```yaml
campaign_name: water_ethanol_dft
output_dir: ./results/dft_db

execution:
  backend: mpi            # "local" or "mpi"
  threads_per_worker: 1
  protocol: tcp
  nanny: false
  dashboard: false
  max_in_flight: 16
  shard_size: 100
  resume: true
  retry_failed: true
  log_every: 10

inputs:
  mode: smiles            # "smiles", "xyz", "parquet", or "pysoftk_linear"
  path: molecules.csv     # columns: mol_id,smiles

pipeline:
  store_topology: true
  primary:
    engine: pyscf         # "gfnff", "tblite", "openmm", "pyscf", or "psi4"
    mode: sp              # "sp" or "opt"
    xc: PBE
    basis: sto-3g
    include_forces: true
```

### 2. Run Locally or Over MPI

**Local execution:**

```bash
pysoftk-hpc run --config configs/example_campaign.yaml --backend local
```

**4-rank `dask-mpi` execution** (1 scheduler + 1 client + 2 compute workers):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mpirun --oversubscribe -np 4 \
  python -m pysoftk_hpc.cli run --config configs/example_campaign.yaml --backend mpi
```

### 3. Minimal SLURM Submission Example

```bash
#!/bin/bash
#SBATCH --job-name=pysoftk-hpc
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

srun python -m pysoftk_hpc.cli run --config configs/example_campaign.yaml --backend mpi
```

---

## Reading Results Back into Python

```python
from pysoftk_hpc.storage import (
    summarize_database,
    query_table,
    row_to_atoms,
    row_to_rdkit_mol,
)

db_dir = "./results/dft_db"
print(summarize_database(db_dir))

rows = query_table(db_dir).to_pylist()
for row in rows:
    atoms = row_to_atoms(row, attach_results=True)
    mol = row_to_rdkit_mol(row)
    print(row["mol_id"], atoms.get_potential_energy(), atoms.get_forces().shape)
```

---

## Running the Test Suite

```bash
pytest -vv -rs
```

GitHub Actions CI continuously validates two isolated stacks:

1. **Core + PySCF + Dask-MPI (Ubuntu / pip):** Storage lifecycle, worker pipelines, PySCF single-point and geomeTRIC optimization, and 4-rank `dask-mpi` execution + resume.
2. **Psi4 + Dask-MPI (conda-forge):** Psi4 single-point and optimization, worker pipelines, and 4-rank `dask-mpi` execution + resume.

---

## Citation

If you use `pysoftk-hpc` in academic work, please cite the repository (update with DOI and publication details once available):

```bibtex
@software{pysoftk_hpc,
  author = {Santana-Bonilla, Alejandro},
  title  = {pysoftk-hpc: Distributed High-Throughput Molecular and Polymer Screening with Dask-MPI and Parquet},
  url    = {[https://github.com/alejandrosantanabonilla/pysoftk-hpc](https://github.com/alejandrosantanabonilla/pysoftk-hpc)},
  year   = {2026}
}
```
