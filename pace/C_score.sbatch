#!/bin/bash
#SBATCH --job-name=C-score
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/C_score_%j.out
#SBATCH --error=logs/C_score_%j.err
#
# Workstream C scorer (notes/research/C_ladder_design.md): one checkpoint, one phase.
#   C_CKPT   a key of wf.c_ladder.CHECKPOINTS
#   C_PHASE  gate | full | floor   (floor must be submitted with --constraint=gpu-a40; the scorer refuses others)
#   C_FORMATS tx:txs (colon-separated; sbatch --export splits values at commas)
#   C_LIMIT  smoke only: items per item set (outputs under smoke/)
#   C_GATE_RULE frozen (default) | D2 (deviation C-D2: reads gates_D2/, Tulu gated on the base's D2 pass)
# Full and floor jobs read the lineage gate file and exit without work unless it lists the checkpoint; Tulu rungs
# run only if the Llama base passed a gate. Weights of "shared" checkpoints come from the shared cache (offline);
# "local" checkpoints are downloaded at the pinned revision to node-local disk and removed at the end.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
C_ROOT=/storage/ice1/2/1/gmat3/research/C
ITEMS="${C_ROOT}/inputs/items_C.jsonl"
CKPT="${C_CKPT:?set C_CKPT}"
PHASE="${C_PHASE:?set C_PHASE}"
FORMATS="${C_FORMATS:-tx:txs}"
FORMATS="${FORMATS//:/,}"
LOCAL="/tmp/wf_C_${SLURM_JOB_ID:-local}"
mkdir -p "${LOCAL}"
trap 'rm -rf "${LOCAL}"' EXIT
echo "=== C ${CKPT} ${PHASE} [${FORMATS}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
df -h /tmp | tail -1 || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
CACHE=$(python -c "from wf.c_ladder import CHECKPOINTS as C; print(C['${CKPT}']['cache'])")
if [[ "${CACHE}" == "shared" ]]; then
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
else
  export HF_HUB_CACHE="${LOCAL}/hub" TRANSFORMERS_CACHE="${LOCAL}/hub"
fi
SHA=$(cut -d' ' -f1 "${C_ROOT}/inputs/items_C.sha256")
EXTRA=()
[[ -n "${C_LIMIT:-}" ]] && EXTRA+=(--limit "${C_LIMIT}")
python -m wf.c_ladder_score --ckpt "${CKPT}" --phase "${PHASE}" --formats "${FORMATS}" --items "${ITEMS}" \
  --items-sha "${SHA}" --out-root "${C_ROOT}" --gate-rule "${C_GATE_RULE:-frozen}" ${EXTRA[@]+"${EXTRA[@]}"}
echo "=== C ${CKPT} ${PHASE} END $(date) ==="
