#!/bin/bash
#SBATCH --job-name=ESp-tests
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 0:20:00
# ESp CPU checks before the freeze (no model): probe file and references with their hashes, the test suite, and the
# full planted-learner acceptance run (both noise levels, 400 simulations each). CODE is a checkout (dev or frozen).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESp
CODE=${CODE:-$R/code}
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
echo "job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) $(date)"
mkdir -p "$R/tests_${SLURM_JOB_ID:-local}"
"$PY" scripts/research/ESp_build_probes.py "$R/tests_${SLURM_JOB_ID:-local}" ${CHECK:+--check}
"$PY" -m pytest -q -p no:cacheprovider tests/research/test_ESp.py
"$PY" scripts/research/ESp_planted.py "$R/tests_${SLURM_JOB_ID:-local}/planted.json" 400
