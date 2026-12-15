#!/usr/bin/env bash
# Sourced by the PB_OB2 jobs. The code directory is passed as OB2_CODE: an immutable per-tag checkout.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/PB_OB2
CODE=${OB2_CODE:?}
CPU_PY=/storage/ice1/2/1/gmat3/envs/x34v2_minigrid/bin/python     # MiniGrid 3.3.0, gymnasium 1.4.0, torch (read only)
TRAIN_PY=/storage/ice1/2/1/gmat3/envs/train/bin/python            # torch, transformers, peft (read only)
cd "$CODE"
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) $(git tag --points-at HEAD | tr '\n' ' ') $(date)"
