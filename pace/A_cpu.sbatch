#!/bin/bash
#SBATCH --job-name=A-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=170G
#SBATCH --time=8:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A_cpu_%j.out
#SBATCH --error=logs/A_cpu_%j.err
#
# Workstream A, E0, all CPU work in one job (the per-user submit limit of 50 is shared by every workstream):
# trajectories on ALFWorld train games (96 shards) and valid_unseen games (8 shards), A_W shards at a time, each with
# its own server (pace/A_gen_worker.sh); then wf/research/prep.py (items, budget, weights, support tables,
# doubting-reader predictions, gates/data_gate.json). A rerun resumes from the saved episodes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
activate_serve
W="${A_W:-24}"
echo "=== A_cpu START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
{
  for s in $(seq 0 95); do echo "train ${s} 96 P:0.2:10,S:0.2:4,P:0.5:6"; done
  for s in $(seq 0 7); do echo "valid_unseen ${s} 8 P:0.2:2,S:0.2:2,P:0.5:2"; done
} | xargs -P "${W}" -L 1 bash -c 'sleep $((RANDOM % 10)); pace/A_gen_worker.sh "$0" "$1" "$2" "$3"' || echo "some shards failed"
echo "=== generation done $(date) ==="
python -m wf.research.prep || echo "prep reports problems (see gates/data_gate.json)"
python scripts/research/A_traj_summary.py "${A_OUT}/traj/train" --examples 5 > "${A_OUT}/data/traj_summary_train.txt" || true
python scripts/research/A_traj_summary.py "${A_OUT}/traj/valid_unseen" --examples 5 > "${A_OUT}/data/traj_summary_valid_unseen.txt" || true
echo "=== A_cpu END $(date) ==="
