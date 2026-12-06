#!/bin/bash
#SBATCH --job-name=A2-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=1:15:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/A2_smoke_%j.out
#SBATCH --error=logs/A2_smoke_%j.err
#
# Workstream A2 (design section 5, step 2), after the freeze: the engineering smoke on the second backbone. (1) A few
# optimizer steps of the learning-rate sweep's code path at one rate (LoRA on OLMo 2, the loss, validation loss,
# throughput), written to runs/smoke_eng and never used for hp.json; (2) the untrained backbone's full evaluation
# (runs/base, the reference every arm is compared with). GPU memory is logged every 30 s.
#   sbatch --export=ALL,A_BACKBONE=olmo2-7b,A_OUT=<A2 dir>,A_SAVE_CURVE_ADAPTERS=0 pace/A2_smoke.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
python -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== A2_smoke START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) backbone=${A_BACKBONE:?} A_OUT=${A_OUT:?} ==="
python -m wf.research.gates require data || { echo "gate data not passed: exiting without work"; exit 0; }
mkdir -p "${A_OUT}/runs/smoke_eng"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total --format=csv -l 30 > "${A_OUT}/runs/smoke_eng/gpu_mem.csv" &
MEMPID=$!
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m wf.research.train_wm --sweep --lrs 4e-4 --sweep-frac 0.05 --out "${A_OUT}/runs/smoke_eng"
python -m wf.research.train_wm --base-only --out "${A_OUT}/runs/base"
kill "${MEMPID}" || true
echo "=== A2_smoke END $(date) ==="
