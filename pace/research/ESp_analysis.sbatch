#!/bin/bash
#SBATCH --job-name=ESp-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
# ESp analysis (CPU; afterany of the GPU jobs). Rebuilds and checks the probe file and references, then writes
# analysis/ESp_metrics.json, ESp_report.md and SHA256SUMS. Platforms without scores read "not computed".
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESp
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) $(date)"
mkdir -p "$R/probes"
"$PY" scripts/research/ESp_build_probes.py "$R/probes" --check
"$PY" scripts/research/ESp_analysis.py "$R"
ls -la "$R/analysis"
