#!/bin/bash
# PB-COR cluster job wrapper: runs the command line given in CMD inside the execution checkout. CPU only.
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --nice=2000
#SBATCH --deadline=2026-12-16T21:00:00
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
cd "$CODE" || exit 1
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date)"
eval "$CMD"; rc=$?
echo "end $(date) rc=$rc"; exit $rc
