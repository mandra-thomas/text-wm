#!/bin/bash
#SBATCH --job-name=X34-smoke
#SBATCH --no-requeue
#SBATCH --nice=1200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:20:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X34_smoke_%j.out
#SBATCH --error=logs/X34_smoke_%j.err
#
# X34 identity smoke (notes/research/x34_smoke_design.md): X2's items, X2's prompt, neutral line only, four models in
# sequence, L40S only. `mkdir -p logs`, reserve 0.34 GPU-h in the ledger, then submit with -A coc -q coc-ice -p ice-gpu.
# Runs only at the X34 smoke freeze tag with a clean tree; weights only from the shared cache.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=/storage/ice1/2/1/gmat3/research/X34
ITEMS="${R}/items/smoke_items.jsonl"
SHA=872d499f4d276b4b266810ab710c834ad55312d968b9f8d3634c3ee8f3dd638c  # pinned: the scorer refuses any other file
MODELS="${X34_MODELS:-qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct}"
mkdir -p logs
TAG=$(git describe --tags --exact-match --match 'research-X34-smoke-frozen-*' HEAD 2>/dev/null) || { echo "HEAD is not an X34 smoke freeze tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
echo "=== X34 smoke [${MODELS}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} items=${SHA} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
rc=0
for m in ${MODELS//:/ }; do
  python -m wf.research.x34.score smoke --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" \
    --out-root "${R}" || rc=1
done
echo "=== X34 smoke END $(date) rc=${rc} ==="
exit ${rc}
