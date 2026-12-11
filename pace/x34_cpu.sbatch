#!/bin/bash
#SBATCH --job-name=X34-cpu
#SBATCH --no-requeue
#SBATCH --nice=1200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/X34_cpu_%j.out
#SBATCH --error=logs/X34_cpu_%j.err
#
# X34 CPU steps. Submit with -A coc -p ice-cpu --nice=1200. X34_MODE:
#   tokcheck  tokenization gate over every arm of every built item, four tokenizers (no weights) -> gates/tokcheck.json
#   readout   the smoke's readout and gate (single writer of gates/smoke/gate.json)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=/storage/ice1/2/1/gmat3/research/X34
X2=/storage/ice1/2/1/gmat3/research/X2
MODELS="qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct"
mkdir -p logs "${R}/gates/smoke"
echo "=== X34 ${X34_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
activate_serve
case "${X34_MODE}" in
  tokcheck)
    args=()
    for f in items_x3.jsonl items_x4_test.jsonl items_x4_test-balanced.jsonl smoke_items.jsonl; do
      args+=(--items "${R}/items/${f}" --items-sha "$(sha256sum "${R}/items/${f}" | cut -d' ' -f1)")
    done
    for f in "${X2}/items/items_x2_textworld.jsonl" "${X2}/items/items_x2_alfworld.jsonl"; do
      args+=(--items "${f}" --items-sha "$(sha256sum "${f}" | cut -d' ' -f1)")
    done
    python -m wf.research.x34.score tokcheck "${args[@]}" --fewshot-dir "${R}/items" --out "${R}/gates/tokcheck.json" \
      --models ${MODELS} ;;
  readout)
    python -m wf.research.x34.smoke_readout --root "${R}" --items "${R}/items/smoke_items.jsonl" \
      --items-sha "$(cat "${R}/items/smoke_items.sha256")" --x2-root "${X2}" --out-dir "${R}/gates/smoke" \
      --models ${MODELS} --commit "$(git rev-parse HEAD)" ;;
  *) echo "unknown X34_MODE"; exit 2 ;;
esac
echo "=== X34 ${X34_MODE} END $(date) ==="
