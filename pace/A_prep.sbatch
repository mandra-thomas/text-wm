#!/bin/bash
#SBATCH --job-name=A-prep
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A_prep_%j.out
#SBATCH --error=logs/A_prep_%j.err
#
# Workstream A, E0 (CPU): evaluation items, budget, outcome weights, support tables, doubting-reader predictions,
# and gates/data_gate.json (wf/research/prep.py). Run after trajectory generation.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
activate_serve
echo "=== A_prep START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
python -m wf.research.prep
python scripts/research/A_traj_summary.py "${A_OUT}/traj/train" --examples 5 > "${A_OUT}/data/traj_summary_train.txt" || true
python scripts/research/A_traj_summary.py "${A_OUT}/traj/valid_unseen" --examples 5 > "${A_OUT}/data/traj_summary_valid_unseen.txt" || true
echo "=== A_prep END $(date) ==="
