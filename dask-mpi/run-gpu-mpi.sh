#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/example_campaign.yaml}"
N_GPUS="${2:-1}"              # Number of GPUs on this machine/node (adds +2 ranks for scheduler & client)
OMP_THREADS="${3:-4}"

TOTAL_RANKS=$((N_GPUS + 2))

export OMP_NUM_THREADS="${OMP_THREADS}"
export MKL_NUM_THREADS="${OMP_THREADS}"
export OPENBLAS_NUM_THREADS=1
export PYSOFTK_HPC_SCRATCH="${PYSOFTK_HPC_SCRATCH:-/tmp/pysoftk_hpc_scratch}"
mkdir -p "${PYSOFTK_HPC_SCRATCH}"

# Set `gpus_per_node: <N_GPUS>` under `execution:` in your YAML so runner.py
# pins Ranks 2..(N_GPUS+1) to GPUs 0..(N_GPUS-1) via MPI.
mpirun -np "${TOTAL_RANKS}" \
    -x OMP_NUM_THREADS \
    -x MKL_NUM_THREADS \
    -x OPENBLAS_NUM_THREADS \
    -x PYSOFTK_HPC_SCRATCH \
    pysoftk-hpc run --config "${CONFIG}" --backend mpi
