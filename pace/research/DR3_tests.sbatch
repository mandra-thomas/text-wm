#!/bin/bash
#SBATCH --job-name=DR3-tests
#SBATCH --no-requeue
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 1:00:00
# DR3: the CPU test suites (DR3, and DR and DR2 whose frozen code DR3 imports), at the checked-out commit.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
cd "$R/code"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
echo "job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) $(date)"
bash --version | head -1
"$PY" -m pytest -q tests/research/test_DR3.py tests/research/test_DR2.py tests/research/test_DR.py 2>&1 | tail -40
