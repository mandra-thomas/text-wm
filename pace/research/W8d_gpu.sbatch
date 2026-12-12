#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
# H200 only: the stored scores that the scoring check compares against were made on an H200 (review I3).
# W8d planner job (notes/research/W8d_design.md, section 10), with W8c's frozen runner and gate, unchanged: the training
# gate must pass at this commit; then the smoke (P then PR seed 3, both configurations, adapter swap) and W8c's gate on
# W8d's adapters and references; then, only if gate.json passes, the closed loops in the training gate's run list
# (threshold units of every seed first, then the value-of-information units); then the analysis, which pairs the 7B
# units with W8c's 1B units for the same seeds and episodes. Each unit is saved when it finishes; a rerun skips finished
# units. No new unit starts after STOP_MIN minutes.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8d
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
STOP_MIN=${STOP_MIN:?STOP_MIN must be set}
N_VOI=160
W8C_RUN=/storage/ice1/2/1/gmat3/research/W8c/run1
W8C_COMMIT=5acfd273a5b05ebf794a5f0709fe58a406f571b9      # research-W8c-design-frozen-2026-12-12-r1
B2RUNS1=/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9
RUNS7=$RUN/runs/OLMo-2-1124-7B/LR9
B2PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=true PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
HEAD=$(git rev-parse HEAD)
T0=$(date +%s)
echo "RUN=$RUN commit $HEAD host $(hostname) $(date) stop after $STOP_MIN min"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep '^research-W8d-design-frozen-' >/dev/null || { echo "not at a W8d freeze tag"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ANA=( "$PY" -m wf.research.w8d.analysis --root7 "$RUN" --root1 "$W8C_RUN" --w8c-commit "$W8C_COMMIT" --commit "$HEAD"
      --probes "$B2PROBES" --b2-runs "$B2RUNS1" --out "$RUN/analysis" )
if ! "$PY" -c "import json,sys; g=json.load(open('$RUN/train_gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
  echo "train_gate.json absent, not passing, or from another commit: no planner run"; "${ANA[@]}" || true; exit 0
fi
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-1124-7B']['path'])")
[[ "$BPATH" == *7df9a82518afdecae4e8c026b27adccc8c1f0032 ]] || { echo "7B snapshot is not B7Bt's revision: $BPATH"; "${ANA[@]}" || true; exit 0; }
SHA=$RUN/adapter_sha256.txt
RUNLIST=$RUN/runlist.txt
rm -f "$RUN/gate.json"; rm -rf "$RUN/smoke"
printf 'P 3 w8\nP 3 voi\nPR 3 w8\nPR 3 voi\n' > "$RUN/smoke_runlist.txt"
"$PY" -m wf.research.w8c.lm --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" --b2-runs "$RUNS7" --probes "$B2PROBES" \
    --base "$BPATH" --adapter-sha "$SHA" --n-check 24 --n-voi 4 --n-w8 10 --device cuda --dtype bf16 --bs 384 \
    --commit "$HEAD" --decompose-arms "" || echo "smoke failed"
"$PY" -m wf.research.w8c.gate --smoke "$RUN/smoke" --refs "$RUN/refs" --out "$RUN/gate.json" \
    --runlist "$RUNLIST" --adapter-sha "$SHA" --b2-runs "$RUNS7" --commit "$HEAD" || echo "gate crashed"
if ! "$PY" -c "import json,sys; g=json.load(open('$RUN/gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
  echo "gate.json absent, not passing, or from another commit: no closed loop run"; "${ANA[@]}" || true; exit 0
fi
echo "smoke and gate done after $(( ($(date +%s) - T0) / 60 )) min"
"$PY" -m wf.research.w8c.lm --out "$RUN/lm" --runlist "$RUNLIST" --b2-runs "$RUNS7" --probes "$B2PROBES" --base "$BPATH" \
    --adapter-sha "$SHA" --n-check 300 --n-voi "$N_VOI" --n-w8 1000 --device cuda --dtype bf16 --bs 384 \
    --stop-at $((T0 + 60 * STOP_MIN)) --commit "$HEAD" --decompose-arms "" || echo "lm exited with an error (finished units are kept)"
"${ANA[@]}" || echo "analysis failed"
echo "done $(date)"
