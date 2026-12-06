#!/bin/bash
#SBATCH --job-name=X1-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X1_gpu_%j.out
#SBATCH --error=logs/X1_gpu_%j.err
#
# X1 scoring (notes/research/x1_design.md), L40S only. Several models per job, one after another; each resumes
# from its own scores.jsonl, so a timed-out job is resubmitted unchanged.
#   X1_FMT=chat  X1_MODELS=qwen3-8b:llama3.1-8b:...   (wf.research.x1.chat_models keys; F1, the families prompt)
#   X1_FMT=tx    X1_MODELS=llama-base:olmo7b-base:... (wf.research.x1.tx_checkpoints keys; F2, Workstream C's tx)
#   X1_LIMIT     smoke only: this many pairs, written under smoke/
# Weights come from the shared cache when it holds the pinned snapshot; otherwise they are downloaded to node-local
# disk for this job and removed at the end (never to scratch).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
X1_ROOT=/storage/ice1/2/1/gmat3/research/X/x1
SHARED=/storage/ice1/2/1/gmat3/hfcache
LOCAL="/tmp/wf_X1_${SLURM_JOB_ID:-local}"
mkdir -p "${LOCAL}" logs
trap 'rm -rf "${LOCAL}"' EXIT
SHA=$(cat "${X1_ROOT}/items/items_x1.sha256")
echo "=== X1 ${X1_FMT:?} [${X1_MODELS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
df -h /tmp | tail -1 || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${X1_LIMIT:-}" ]] && EXTRA+=(--limit "${X1_LIMIT}")
rc=0
for m in ${X1_MODELS//:/ }; do
  repo=$(python -c "from wf.research import x1; s=x1.chat_models() if '${X1_FMT}'=='chat' else x1.tx_checkpoints(); v=s['${m}']; print(getattr(v,'hf_id',None) or v['repo'])")
  if [[ -d "${SHARED}/models--${repo//\//--}" ]]; then
    export HF_HUB_CACHE="${SHARED}" TRANSFORMERS_CACHE="${SHARED}" HF_HUB_OFFLINE=1
  else
    export HF_HUB_CACHE="${LOCAL}/hub" TRANSFORMERS_CACHE="${LOCAL}/hub"; unset HF_HUB_OFFLINE
  fi
  echo "--- ${m} (${repo}) cache=${HF_HUB_CACHE} $(date)"
  if [[ "${X1_FMT}" == chat ]]; then
    python -m wf.research.x1 score-chat --model "${m}" --items "${X1_ROOT}/items/items_x1.jsonl" --items-sha "${SHA}" \
      --out-root "${X1_ROOT}" ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
  else
    python -m wf.research.x1 score-tx --ckpt "${m}" --items "${X1_ROOT}/items/items_x1.jsonl" --items-sha "${SHA}" \
      --out-root "${X1_ROOT}" ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
  fi
  rm -rf "${LOCAL}/hub"
done
echo "=== X1 ${X1_FMT} END $(date) rc=${rc} ==="
exit ${rc}
