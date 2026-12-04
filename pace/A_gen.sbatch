#!/bin/bash
#SBATCH --job-name=A-gen
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=170G
#SBATCH --time=4:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A_gen_%A_%a.out
#SBATCH --error=logs/A_gen_%A_%a.err
#
# Workstream A, E0: scripted-policy trajectories on the ALFWorld server, CPU only (notes/research/A_natural_trajectories_design.md).
# Each array task runs A_W workers in parallel, each on its own shard (shard = task * A_W + worker, of A_N) and its own
# ALFWorld server, restarted every A_MAX episodes (the server grows about 36 MB per reset). A rerun resumes from the
# saved episodes. The per-user limit on submitted jobs (50, shared by every workstream) is why workers share a job.
#   sbatch --array=0-3 --export=ALL,A_SPLIT=train,A_N=96,A_W=24,A_POLICIES=P:0.2:10,S:0.2:4,P:0.5:6 pace/A_gen.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
SPLIT="${A_SPLIT:?}"
N="${A_N:?}"
W="${A_W:-8}"
T="${SLURM_ARRAY_TASK_ID:?}"
OUT="${A_OUT:?}/traj/${SPLIT}"
mkdir -p "${OUT}"
activate_serve
echo "=== A_gen ${SPLIT} task ${T} (${W} workers of ${N} shards) START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="

worker() {  # one shard: its own server (own pid file), restarted between rounds
  local shard="$1" round rc
  export ALFWORLD_PID_FILE="${PROJECT_ROOT}/logs/alfworld_${SLURM_JOB_ID:-local}_w${shard}.pid"
  export SLURM_JOB_ID="${SLURM_JOB_ID:-0}"
  for round in $(seq 1 60); do
    start_alfworld_server >"${PROJECT_ROOT}/logs/A_gen_srv_${SLURM_JOB_ID}_${shard}.log" 2>&1 || { sleep 20; continue; }
    set +e
    python -m wf.research.gen_trajectories --split "${SPLIT}" --shard "${shard}/${N}" --k 1 \
      --policies "${A_POLICIES:?}" --out "${OUT}" --max-episodes "${A_MAX:-150}"
    rc=$?
    set -e
    stop_alfworld_server || true
    [[ "${rc}" == 0 ]] && { echo "shard ${shard} complete $(date)"; return 0; }
    [[ "${rc}" != 3 ]] && { echo "shard ${shard} generator failed rc=${rc}" >&2; return "${rc}"; }
  done
  return 1
}

pids=()
for w in $(seq 0 $((W - 1))); do
  shard=$((T * W + w))
  [[ "${shard}" -ge "${N}" ]] && continue
  (worker "${shard}") > "${PROJECT_ROOT}/logs/A_gen_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
  pids+=($!)
  sleep 3
done
fail=0
for p in "${pids[@]}"; do wait "${p}" || fail=1; done
echo "=== A_gen task ${T} END $(date) fail=${fail} ==="
exit "${fail}"
