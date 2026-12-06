#!/bin/bash
#SBATCH --job-name=A2-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A2_analysis_%j.out
#SBATCH --error=logs/A2_analysis_%j.err
#
# Workstream A2 (design section 6): the frozen analysis, once every planned run has finished or failed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
echo "=== A2_analysis START $(date) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
mkdir -p "${A_OUT:?}/analysis"
python scripts/research/A2_analysis.py --runs "${A_OUT}/runs" --items "${A_OUT}/items" --data "${A_OUT}/data" \
  --a-metrics "${A_SRC:?}/analysis/A_metrics_frozen_19runs.json" --out "${A_OUT}/analysis/A2_metrics.json"
sha256sum "${A_OUT}/analysis/A2_metrics.json"
echo "=== A2_analysis END $(date) ==="
