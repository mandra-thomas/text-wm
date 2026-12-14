#!/bin/bash
#SBATCH --job-name=AH-provgate
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/AH_provgate_%j.out
#SBATCH --error=logs/AH_provgate_%j.err
# Provisional G1 for plain-text Qwen3-8B (notes/research/agent_harm_provisional_gate_plan.md). Resumable.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
activate_serve
echo "=== AH provisional gate START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
AH_ROOT="${AH_ROOT:-/storage/ice1/2/1/gmat3/research/AH}"
python scripts/research/AH_provisional_gate.py "${AH_ROOT}/inputs/d_exposure_label" "${AH_ROOT}/runs/provisional_gate"
python scripts/research/AH_provisional_gate.py --summarize "${AH_ROOT}/runs/provisional_gate"
echo "=== END $(date) ==="
