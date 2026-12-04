#!/bin/bash
#SBATCH --job-name=A-gen
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A_gen_%A_%a.out
#SBATCH --error=logs/A_gen_%A_%a.err
#
# Workstream A, E0: scripted-policy trajectories on the ALFWorld server, CPU only (notes/research/A_natural_trajectories_design.md).
# One array task per shard; the server is restarted every A_MAX episodes (it grows about 36 MB per reset), and a
# rerun resumes from the saved episodes.
#   sbatch --array=0-99 --export=ALL,A_SPLIT=train,A_N=100,A_K=...,A_POLICIES=... pace/A_gen.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
SPLIT="${A_SPLIT:?}"
N="${A_N:?}"
I="${SLURM_ARRAY_TASK_ID:?}"
OUT="${A_OUT:?}/traj/${SPLIT}"
mkdir -p "${OUT}"
cleanup() { stop_alfworld_server || true; }
trap cleanup EXIT
activate_serve
echo "=== A_gen ${SPLIT} shard ${I}/${N} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
for round in $(seq 1 40); do
  start_alfworld_server
  set +e
  python -m wf.research.gen_trajectories --split "${SPLIT}" --shard "${I}/${N}" --k "${A_K:-1}" \
    --policies "${A_POLICIES:?}" --out "${OUT}" --max-episodes "${A_MAX:-150}"
  rc=$?
  set -e
  stop_alfworld_server || true
  if [[ "${rc}" == 0 ]]; then echo "=== shard complete $(date) ==="; exit 0; fi
  if [[ "${rc}" != 3 ]]; then echo "generator failed rc=${rc}" >&2; exit "${rc}"; fi
done
echo "too many rounds" >&2
exit 1
