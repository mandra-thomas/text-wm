#!/bin/bash
#SBATCH --job-name=E-score
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/E_score_%j.out
#SBATCH --error=logs/E_score_%j.err
#
# Workstream E scorer (notes/research/E_mechanism_design.md). Submit from the clone of the frozen tag:
#   sbatch -A coc -q coc-ice --export=ALL,E_ARMS=qwen_plain:llama_chat:qwen_block,E_PHASE=smoke pace/research/E_score.sbatch
#   E_ARMS   colon-separated arms of scripts/research/E_score.py ARMS, run in order (the smoke runs all three;
#            the full run submits one arm per job)
#   E_PHASE  smoke | full | floor   (floor must be submitted with --constraint=gpu-a40; the scorer refuses others)
# full and floor exit without work unless <root>/smoke/gate_<arm>.json says pass.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E_ROOT=/storage/ice1/2/1/gmat3/research/E
ITEMS_SHA=9effcf378640f9ef853121880636315a808176391c4e3d824e5542ec6e605b3c
LEXSEM_DIR=/storage/ice1/2/1/gmat3/text-wm-lexsem/runs/lexsem
PHASE="${E_PHASE:?set E_PHASE}"
ARMS="${E_ARMS:?set E_ARMS}"
echo "=== E ${PHASE} [${ARMS}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${E_LIMIT:-}" ]] && EXTRA+=(--limit "${E_LIMIT}")
for ARM in ${ARMS//:/ }; do
  python scripts/research/E_score.py --arm "${ARM}" --phase "${PHASE}" --items "${E_ROOT}/inputs/items_E.jsonl" \
    --items-sha "${ITEMS_SHA}" --root "${E_ROOT}" --lexsem-dir "${LEXSEM_DIR}" ${EXTRA[@]+"${EXTRA[@]}"}
done
echo "=== E ${PHASE} END $(date) ==="
