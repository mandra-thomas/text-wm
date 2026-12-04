#!/bin/bash
#SBATCH --job-name=D-label
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
# About 1 busy core; the server grows about 36 MB per reset, one reset per candidate.
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
# Workstream D labelling, CPU only: Stage 1b's labelling, unchanged (one fresh replay per distinct candidate on the
# real server), then one scene scan per game. 24 shards; each job runs the shards in D_SHARDS in parallel, one ALFWorld
# server each (at most 8 queued jobs per workstream). A run stops after max_replays_per_job (300) replays (PARTIAL),
# its server restarts and the run resumes, so each server stays near 11 GB. Waits for every sampling shard (refuses
# to start otherwise).
#SBATCH --time=4:00:00
#SBATCH --partition=coc-cpu
#SBATCH --output=logs/D_label_%j.out
#SBATCH --error=logs/D_label_%j.err
#
#   DX_RUN=d_exposure_label D_SHARDS=0,1,2,3,4,5,6,7 WF_N_SHARDS=24 bash pace/submit.sh d_exposure_label.sbatch
# A shard cut off by the time limit: the same command with WF_RESUME=1 in --export.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"

if [[ ! -f "${RUNS_DIR}/FILED.txt" ]]; then
  echo "ERROR: ${RUNS_DIR}/FILED.txt missing — refusing to run (protocol §6)." >&2
  exit 2
fi
RUN="${DX_RUN:?set DX_RUN to d_exposure_label or d_exposure_label_smoke}"
case "${RUN}" in
  d_exposure_label|d_exposure_label_smoke) ;;
  *) echo "ERROR: DX_RUN must be a d_exposure_label run, not ${RUN}" >&2; exit 2 ;;
esac
SHARDS="${D_SHARDS:-${WF_SHARD:-0}}"
echo "=== ${RUN} shards ${SHARDS} of ${WF_N_SHARDS:-config} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
label_shard() {  # one shard: its own server (own pid file and port), restarted after each PARTIAL stop
  local i="$1" rc=0 status
  export WF_SHARD="${i}"
  export ALFWORLD_PID_FILE="${PROJECT_ROOT}/logs/alfworld_${SLURM_JOB_ID:-local}_s${i}.pid"
  trap 'stop_alfworld_server || true' EXIT
  while true; do
    start_alfworld_server
    set +e
    run_wf "${RUN}"
    rc=$?
    set -e
    stop_alfworld_server || true
    status=$(ls "${RUNS_DIR}/${RUN}"/shard_*/STATUS.md 2>/dev/null | grep "shard_$(printf %02d "${i}")_of_" | head -1)
    if [[ -n "${status}" ]] && grep -q "PARTIAL" "${status}"; then
      export WF_RESUME=1
      continue
    fi
    break
  done
  echo "--- shard ${i} END $(date) rc=${rc}"
  return "${rc}"
}
pids=()
for i in ${SHARDS//,/ }; do
  ( label_shard "${i}" ) > "logs/D_label_${SLURM_JOB_ID:-local}_s${i}.log" 2>&1 &
  pids+=($!)
  sleep 20  # servers bind ports one after another
done
rc=0
for p in "${pids[@]}"; do wait "${p}" || rc=$?; done
echo "=== ${RUN} END $(date) rc=${rc} ==="
exit "${rc}"
