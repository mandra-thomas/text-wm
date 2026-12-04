#!/bin/bash
#SBATCH --job-name=D-label
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
# About 1 busy core; the server grows about 36 MB per reset, one reset per candidate.
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
# Workstream D labelling, CPU only: Stage 1b's labelling, unchanged (one fresh replay per distinct candidate on the
# real server). 24 shards. A job stops after max_replays_per_job replays (PARTIAL), the server restarts and the run
# resumes, so memory stays bounded. Waits for every sampling shard (it refuses to start otherwise).
#SBATCH --time=4:00:00
#SBATCH --partition=coc-cpu
#SBATCH --output=logs/D_label_%j.out
#SBATCH --error=logs/D_label_%j.err
#
#   sbatch --export=ALL,DX_RUN=d_exposure_label,WF_SHARD=0,WF_N_SHARDS=24 pace/d_exposure_label.sbatch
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
echo "=== ${RUN} shard ${WF_SHARD:-config} of ${WF_N_SHARDS:-config} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
cleanup() { stop_alfworld_server || true; }
trap cleanup EXIT
rc=0
while true; do
  start_alfworld_server
  set +e
  run_wf "${RUN}"
  rc=$?
  set -e
  stop_alfworld_server || true
  status=$(ls "${RUNS_DIR}/${RUN}"/shard_*/STATUS.md 2>/dev/null | grep "shard_$(printf %02d "${WF_SHARD:-0}")_of_" | head -1)
  if [[ -n "${status}" ]] && grep -q "PARTIAL" "${status}"; then
    export WF_RESUME=1
    continue
  fi
  break
done
echo "=== ${RUN} END $(date) rc=${rc} ==="
exit "${rc}"
