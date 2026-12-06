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
# A2 tree and backbone, after pace.env (which _common.sh sources) has had its say (review S1)
[[ "${A_OUT:-}" == "/storage/ice1/2/1/gmat3/research/A2" ]] || { echo "A_OUT=${A_OUT:-} is not A2's tree; refusing"; exit 1; }
[[ "${A_BACKBONE:-}" == "olmo2-7b" ]] || { echo "A_BACKBONE=${A_BACKBONE:-} is not olmo2-7b; refusing"; exit 1; }
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
echo "=== A2_analysis START $(date) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
mkdir -p "${A_OUT:?}/analysis"
python scripts/research/A2_analysis.py --runs "${A_OUT}/runs" --items "${A_OUT}/items" --data "${A_OUT}/data" \
  --a-metrics "${A_SRC:?}/analysis/A_metrics_frozen_19runs.json" --out "${A_OUT}/analysis/A2_metrics.json"
cat "${A_OUT}/analysis/SHA256SUMS"
echo "=== A2_analysis END $(date) ==="
