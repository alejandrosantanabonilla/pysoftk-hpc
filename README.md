# pysoftk-hpc

[![CI](https://github.com/alejandrosantanabonilla/pysoftk-hpc/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandrosantanabonilla/pysoftk-hpc/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

**High-throughput, fault-tolerant molecular and polymer screening for HPC clusters.**

`pysoftk-hpc` orchestrates large-scale atomistic and quantum-chemical campaigns across MPI allocations using `dask-mpi`, executes calculations through a unified multi-engine registry (**PySoftK 2.0**, **PySCF**, **Psi4**, and custom calculators), and writes lossless molecular geometries, energies, forces, and RDKit topologies directly into sharded **Apache Parquet** datasets.

---

## Key Features

* **Distributed `dask-mpi` Orchestration:** Runs seamlessly from a laptop (`--backend local`) to multi-node SLURM allocations (`--backend mpi`) with bounded sliding-window submission (`max_in_flight`) to keep scheduler memory constant.
* **Pluggable Multi-Fidelity Engines:** Built-in support for native PySoftK 2.0 calculators (`gfnff`, `tblite`, `openmm`) and quantum chemistry engines (`pyscf` + `geomeTRIC`, `psi4`), with isolated per-task scratch directories and strict thread pinning (`OMP_NUM_THREADS=1`).
* **HPC-Friendly Sharded Parquet Storage:** Avoids filesystem metadata bottlenecks by flushing results in configurable Parquet shards (`shard_size`) with full lossless reconstruction into ASE `Atoms` (including energies and forces) and RDKit `Mol` objects.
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
