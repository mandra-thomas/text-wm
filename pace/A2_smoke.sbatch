#!/bin/bash
#SBATCH --job-name=A2-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=1:45:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/A2_smoke_%j.out
#SBATCH --error=logs/A2_smoke_%j.err
#
# Workstream A2 (design section 5, step 2), after the freeze: the engineering smoke on the second backbone, every
# output under runs/smoke_eng (never read by a later run) except the backbone's evaluation:
#   1. the sweep code path at one rate, a few steps, with the per-rate curve scoring (runs/smoke_eng/sweep)
#   2. the arm path, S seed 1, 4 optimizer steps with resume state and curve evaluation at every checkpoint step:
#      a simulated kill after step 2, a separate process resuming it, the final adapter saved, reloaded and scored
#      against the in-memory model (runs/smoke_eng/arm); and the same 4 steps uninterrupted (runs/smoke_eng/arm_ref)
#   3. the untrained backbone's full evaluation (runs/base, the reference of design section 6.1)
#   4. the fixed readout (scripts/research/A2_smoke_readout.py): no goal-effect quantity is printed
# GPU memory is logged every 30 s.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
# A2 tree and backbone, after pace.env (which _common.sh sources) has had its say (review S1)
[[ "${A_OUT:-}" == "/storage/ice1/2/1/gmat3/research/A2" ]] || { echo "A_OUT=${A_OUT:-} is not A2's tree; refusing"; exit 1; }
[[ "${A_BACKBONE:-}" == "olmo2-7b" ]] || { echo "A_BACKBONE=${A_BACKBONE:-} is not olmo2-7b; refusing"; exit 1; }
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
python -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== A2_smoke START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l) backbone=${A_BACKBONE} A_OUT=${A_OUT} ==="
python -m wf.research.gates require data || { echo "gate data not passed: exiting without work"; exit 0; }
SM="${A_OUT}/runs/smoke_eng"
rm -rf "${SM}"
mkdir -p "${SM}"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total --format=csv -l 30 > "${SM}/gpu_mem.csv" &
MEMPID=$!
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m wf.research.train_wm --sweep --lrs 4e-4 --sweep-frac 0.03 --out "${SM}/sweep"
python -m wf.research.train_wm --engineering-smoke --stop-after 2 --out "${SM}/arm"
python -m wf.research.train_wm --engineering-smoke --resume --out "${SM}/arm"
python -m wf.research.train_wm --engineering-smoke --out "${SM}/arm_ref"
python -m wf.research.train_wm --base-only --out "${A_OUT}/runs/base"
kill "${MEMPID}" || true
python scripts/research/A2_smoke_readout.py
echo "=== A2_smoke END $(date) ==="
