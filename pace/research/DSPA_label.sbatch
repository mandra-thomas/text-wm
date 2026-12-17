#!/bin/bash
#SBATCH --job-name=DSPA-label
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# CPU-only uniform ALFWorld replay labeler (D1 Blocker 1 fix).
source "${DSPA_CODE_HINT:?}/pace/research/DSPA_env.sh"
START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${DSPA_LIMIT_S:-2400} ))}"
STOP=$(( END - 180 ))

export WORD2WORLD_ROOT="${WORD2WORLD_ROOT:-/storage/ice1/2/1/gmat3/word2world}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/storage/ice1/2/1/gmat3/alfworld_data}"
export WF_ALFWORLD_PYTHON="${WF_ALFWORLD_PYTHON:-/storage/ice1/2/1/gmat3/envs/alfworld/bin/python}"
export WF_ALFWORLD_LOG="${DSPA_CODE}/logs/alfworld_label_${SLURM_JOB_ID:-local}.log"
mkdir -p "${DSPA_CODE}/logs"

ITEMS="${DSPA_ITEMS:?}"
OUT="${DSPA_OUT:?}"
SHARD="${DSPA_SHARD:-0/1}"

echo "=== DSPA-label START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} shard=${SHARD} ==="
while true; do
  set +e
  PYTHONPATH="${DSPA_CODE}" "${PY}" -m wf.research.ds_pa.label_withlist \
    --items "${ITEMS}" --out "${OUT}" --shard "${SHARD}" \
    --max-replays-per-run 600 --stop-epoch "${STOP}"
  rc=$?
  set -e
  echo "=== DSPA-label iter rc=${rc} $(date) ==="
  if [[ $rc -eq 4 ]]; then
    continue
  fi
  exit $rc
done
