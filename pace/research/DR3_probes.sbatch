#!/bin/bash
#SBATCH --job-name=DR3-probes
#SBATCH --no-requeue
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
# DR3: build the three fresh probe files and the main file's exact references (CPU, no model).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
CODE=${CODE:-$R/code}
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) $(date)"
"$PY" scripts/research/DR3_build_probes.py "$R/probes"
