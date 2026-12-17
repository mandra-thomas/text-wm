#!/bin/bash
#SBATCH --job-name=DSPA-label
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# CPU-only uniform ALFWorld replay labeler (D1 Blocker 1 fix).
set -euo pipefail
cd "${DSPA_CODE_HINT:?}"
export SLURM_SUBMIT_DIR="${DSPA_CODE_HINT}"
export DSPA_BASE="/storage/ice1/2/1/gmat3/research/DSPA"
export WORD2WORLD_ROOT="/storage/ice1/2/1/gmat3/text-wm/third_party/Word2World"
export ALFWORLD_DATA="/home/hice1/gmat3/.cache/alfworld"
export SERVE_ENV="/storage/ice1/2/1/gmat3/text-wm/.envs/serve"

# shellcheck disable=SC1091
source "${DSPA_CODE_HINT}/pace/_common.sh"
export ALFWORLD_PID_FILE="${DSPA_BASE}/logs/alfworld_label_${SLURM_JOB_ID:-local}.pid"
export PYTHONPATH="${DSPA_CODE_HINT}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${DSPA_BASE}/logs" "${DSPA_OUT:?}"

START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${DSPA_LIMIT_S:-2400} ))}"
STOP=$(( END - 180 ))
cleanup() { stop_alfworld_server || true; }
trap cleanup EXIT

activate_serve
SHARD="${DSPA_SHARD:-0/1}"
echo "=== DSPA-label START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} shard=${SHARD} ==="
rc=0
while true; do
  start_alfworld_server
  set +e
  python -m wf.research.ds_pa.label_withlist \
    --items "${DSPA_ITEMS:?}" \
    --out "${DSPA_OUT}" \
    --shard "${SHARD}" \
    --max-replays-per-run 400 \
    --stop-epoch "${STOP}"
  rc=$?
  set -e
  stop_alfworld_server || true
  echo "=== DSPA-label iter rc=${rc} $(date) ==="
  if (( rc == 4 )); then continue; fi
  break
done
echo "=== DSPA-label END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s ==="
exit "${rc}"
