#!/bin/bash
#SBATCH --job-name=X2tx-cpu
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/X2tx_cpu_%j.out
#SBATCH --error=logs/X2tx_cpu_%j.err
#
# X2-D1 CPU steps (notes/research/x2_d1_tx_design.md). Submit with --nice=1000.
#   X2TX_MODE=check       dry run: build and check every sequence for every model and item set (tokenizers only)
#   X2TX_MODE=smoke-gate  scripts/research/x2_tx_smoke_readout.py -> gates/smoke_gate_tx.json (exact counts)
#   X2TX_MODE=analyse     wf.research.x2.analysis_tx -> analysis/metrics_tx.json
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
X2_ROOT=/storage/ice1/2/1/gmat3/research/X2
M="${X2TX_MODELS:-qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct}"
mkdir -p "${X2_ROOT}/gates" "${X2_ROOT}/analysis" logs
echo "=== X2-D1 ${X2TX_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
activate_serve
case "${X2TX_MODE}" in
  check)
    for m in ${M//:/ }; do
      for env in textworld alfworld; do
        python -m wf.research.x2.score_tx --model "${m}" --env "${env}" --items "${X2_ROOT}/items/items_x2_${env}.jsonl" \
          --items-sha "$(cat "${X2_ROOT}/items/items_x2_${env}.sha256")" --out-root /tmp/x2tx_check --check-only
      done
    done
    ;;
  smoke-gate)
    python scripts/research/x2_tx_smoke_readout.py --root "${X2_ROOT}" --limit "${X2TX_LIMIT:-10}" --models "${M}" \
      --gate "${X2_ROOT}/gates/smoke_gate_tx.json"
    ;;
  analyse)
    python -m wf.research.x2.analysis_tx --root "${X2_ROOT}" --out "${X2_ROOT}/analysis/metrics_tx.json"
    ;;
  *) echo "unknown X2TX_MODE ${X2TX_MODE}" >&2; exit 2 ;;
esac
echo "=== X2-D1 ${X2TX_MODE} END $(date) ==="
