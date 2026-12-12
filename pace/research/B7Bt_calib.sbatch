#!/bin/bash
#SBATCH --job-name=B7Bt-calib
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
#SBATCH --time=1:15:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/B7Bt/logs/calib_%j.out
#
# B7Bt learning-rate calibration (notes/research/B7Bt_design.md, section 5): arm S, generator LR9, seed 900, at each rate
# of the pre-set grid, with B2's runner (no midpoint scoring, no adapter kept); then the gate writes calib/gate.json.
# Finished rates are skipped, so resubmitting resumes. No other arm is trained here.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B7Bt
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
echo "commit $(git rev-parse HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
[[ "$(sha256sum $PROBES | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs"; exit 3; }
BASE=allenai/OLMo-2-1124-7B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
for LR in 3e-5 1e-4 3e-4; do
  OUT=$R/calib/lr$LR
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  echo "== $(date) lr $LR"
  "$PY" -m wf.research.b2.run --out "$OUT" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm S --seed 900 \
      --probes "$PROBES" --lr "$LR" --mid-sets "" < /dev/null || echo "FAILED lr $LR"
done
"$PY" scripts/research/B7Bt_gate.py $R/calib $PROBES $R/calib/gate.json
