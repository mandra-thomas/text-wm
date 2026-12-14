#!/bin/bash
#SBATCH --job-name=B-house
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
# bf16 needed (no V100); any of these fits a 1B LoRA run, the 7B runs ask for A100/H100/H200 explicitly.
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)
#
# Runs the lines of RUNLIST (one run per line: BASE_ID GEN ARM SEED [extra args for wf.research.house.run]) in order,
# in one job, so the base model is read from disk once per line but the job is scheduled once. Each run resumes or is
# skipped when its DONE file exists. If GATE is set, the job does no work unless GATE exists and says "pass": true.
#   sbatch -A coc -q coc-ice -p ice-gpu -t 3:00:00 --export=ALL,RUNLIST=...,OUTROOT=...,PROBES=...,GATE=... B_runs.sbatch
set -euo pipefail
CODE=/storage/ice1/2/1/gmat3/research/B/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=/storage/ice1/2/1/gmat3/research/B/.cache
cd "$CODE"
if [[ -n "${GATE:-}" ]]; then
  if [[ ! -f "$GATE" ]] || ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$GATE')).get('pass') is True else 1)"; then
    echo "GATE $GATE absent or not passing: no work done"; exit 0
  fi
fi
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
# the learning rate chosen at the gate is used for every line (review item 4)
LR=$("$PY" -c "import json;print(json.load(open('${GATE:?GATE must be set}'))['lr'])")
echo "learning rate from gate: $LR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
REV=/storage/ice1/2/1/gmat3/research/olmo_revisions.json
while read -r BASE GEN ARM SEED EXTRA; do
  [[ -z "${BASE}" || "${BASE}" == \#* ]] && continue
  BPATH=$("$PY" -c "import json;print(json.load(open('$REV'))['$BASE']['path'])")
  OUT="${OUTROOT}/${BASE##*/}/${GEN}/${ARM}/seed${SEED}"
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  echo "== $(date) $BASE $GEN $ARM $SEED $EXTRA"
  # shellcheck disable=SC2086
  "$PY" -m wf.research.house.run --out "$OUT" --base "$BPATH" --base-id "$BASE" --gen "$GEN" --arm "$ARM" \
      --seed "$SEED" --probes "$PROBES" --lr "$LR" $EXTRA
done < "$RUNLIST"
echo "all lines done $(date)"
