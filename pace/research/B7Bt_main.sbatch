#!/bin/bash
#SBATCH --job-name=B7Bt-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
#SBATCH --time=10:40:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/B7Bt/logs/main_%j.out
#
# B7Bt stage B (notes/research/B7Bt_design.md, section 8): arms P, PR, S on both worlds at the learning rate chosen by the
# calibration gate, seeds 3 to 7; then PRm on seeds 3 to 6; then seed 8. B2's runner, no midpoint scoring, no adapter
# kept. Does nothing unless calib/gate.json passes. Finished runs are skipped, so resubmitting resumes.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B7Bt
CODE=$R/code_b
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git describe --exact-match --match "research-B7Bt-main-frozen-*" >/dev/null || { echo "checkout is not at the stage-B tag"; exit 3; }
GATE=$R/calib/gate.json
[[ -f $GATE ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$GATE')).get('pass') is True else 1)" \
  || { echo "calibration gate absent or not passing: no work done"; exit 0; }
LR=$("$PY" -c "import json;print(json.load(open('$GATE'))['lr'])")
echo "commit $(git rev-parse HEAD); learning rate from the calibration gate: $LR"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
[[ "$(sha256sum $PROBES | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs"; exit 3; }
BASE=allenai/OLMo-2-1124-7B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
RUN_LINES=""
for SEED in 3 4 5 6 7; do for GEN in LR1 LR9; do for ARM in P PR S; do RUN_LINES+="$GEN $ARM $SEED"$'\n'; done; done; done
for SEED in 3 4 5 6; do for GEN in LR1 LR9; do RUN_LINES+="$GEN PRm $SEED"$'\n'; done; done
for GEN in LR1 LR9; do for ARM in P PR S; do RUN_LINES+="$GEN $ARM 8"$'\n'; done; done
fails=0
while read -r GEN ARM SEED; do
  [[ -z "$GEN" ]] && continue
  OUT=$R/runs/${BASE##*/}/$GEN/$ARM/seed$SEED
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  echo "== $(date) $GEN $ARM $SEED"
  ARGS=(--out "$OUT" --base "$BPATH" --base-id "$BASE" --gen "$GEN" --arm "$ARM" --seed "$SEED" --probes "$PROBES" --lr "$LR" --mid-sets "")
  "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null || { echo "RETRY $OUT"; "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null; } \
    || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }
done <<< "$RUN_LINES"
echo "all runs done $(date), failed runs: $fails"
exit $(( fails > 0 ? 1 : 0 ))
