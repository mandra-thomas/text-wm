#!/bin/bash
#SBATCH --job-name=ESp-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH --deadline=2026-12-16T16:00:00
# ESp analysis (CPU; afterany of the GPU jobs). Rebuilds and checks the probe file and references, then writes
# analysis/ESp_metrics.json, ESp_report.md and SHA256SUMS. Platforms without scores read "not computed". Only models
# finished at this checkout's commit are read (others are reported as 'other_commit').
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESp
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-ESp-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an ESp freeze tag: no analysis"; exit 3; }
echo "tag $TAG"
echo "job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) $(date)"
mkdir -p "$R/probes"
"$PY" scripts/research/ESp_build_probes.py "$R/probes" --check
"$PY" scripts/research/ESp_analysis.py "$R"
ls -la "$R/analysis"
