#!/bin/bash
#SBATCH --job-name=B-house-hp
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)
#
# Learning-rate choice and competence gate (B design, section 6.1): the S arm at LR9 with the HP seed (900, never used
# in the grid) at three learning rates; then scripts/research/B_gate.py writes $OUTROOT/gate.json.
# SMOKE=1: one tiny run (500 trajectories, 1 epoch) to check the pipeline end to end; no gate.
set -euo pipefail
CODE=/storage/ice1/2/1/gmat3/research/B/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=/storage/ice1/2/1/gmat3/research/B/.cache
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BASE=${BASE:-allenai/OLMo-2-0425-1B}
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
if [[ "${SMOKE:-0}" == "1" ]]; then
  for ARM in Q T PR C; do
    "$PY" -m wf.research.house.run --out "$OUTROOT/smoke/$ARM" --base "$BPATH" --base-id "$BASE" --gen LR9 \
        --arm "$ARM" --seed 901 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --score-mid
  done
  exit 0
fi
for LR in ${LRS:-1e-4 3e-4 1e-3}; do
  "$PY" -m wf.research.house.run --out "$OUTROOT/lr$LR" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm S \
      --seed 900 --probes "$PROBES" --lr "$LR"
done
"$PY" scripts/research/B_gate.py "$OUTROOT" "$PROBES" "$OUTROOT/gate.json"
