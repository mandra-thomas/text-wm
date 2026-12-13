#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
# W8e (notes/research/W8e_design.md, section 10): tests; then the 1B phase (B2's 12 LR9 adapters) and, only if the 1B
# gate passed, the 7B phase (W8d's 12 adapters; needs W8d's training gate at W8d's commit); each phase runs its own gate
# (base revision, upstream, adapters, exposure, routing, smoke) before any main run; then the analysis. Models are saved
# as they finish; a rerun at the same commit skips them. No new model starts after STOP_MIN minutes.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8e
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
STOP_MIN=${STOP_MIN:?STOP_MIN must be set}
# Deviation W8e-D1 (2026-12-13, owner's decision): PHASES=1B runs the 1B phase only; the default runs both.
PHASES=${PHASES:-1B 7B}
W8D=/storage/ice1/2/1/gmat3/research/W8d/run1
B2RUNS=/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9
PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=true PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
HEAD=$(git rev-parse HEAD)
T0=$(date +%s)
echo "RUN=$RUN commit $HEAD host $(hostname) $(date) stop after $STOP_MIN min, phases $PHASES"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep '^research-W8e-design-frozen-' >/dev/null || { echo "not at a W8e freeze tag"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$RUN"
ANA=( "$PY" -m wf.research.w8e.analysis --root "$RUN" --refs "$W8D/refs" --train-gate "$W8D/train_gate.json"
      --commit "$HEAD" --out "$RUN/analysis" )
"$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8e.py \
    "tests/research/test_w8d.py::test_reused_modules_are_byte_identical_to_w8c_freeze" \
    || { echo "tests failed: no run"; exit 0; }
base() { "$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$1']['path'])"; }
COMMON=( --probes "$PROBES" --refs "$W8D/refs" --commit "$HEAD" --n 1000 --smoke-n 20 --bs 384 --dtype bf16
         --stop-at $((T0 + 60 * STOP_MIN)) )
"$PY" -m wf.research.w8e.run --size 1B --out "$RUN/lm1B" --runs "$B2RUNS" \
    --manifest "$CODE/pace/research/W8c_adapter_sha256.txt" --base "$(base allenai/OLMo-2-0425-1B)" "${COMMON[@]}" \
    || echo "1B phase exited with an error (finished models are kept)"
if [[ " $PHASES " != *" 7B "* ]]; then
  echo "7B phase not run: PHASES=$PHASES (deviation W8e-D1)"
elif "$PY" -c "import json,sys; g=json.load(open('$RUN/lm1B/gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
  "$PY" -m wf.research.w8e.run --size 7B --out "$RUN/lm7B" --runs "$W8D/runs/OLMo-2-1124-7B/LR9" \
      --manifest "$W8D/adapter_sha256.txt" --train-gate "$W8D/train_gate.json" \
      --base "$(base allenai/OLMo-2-1124-7B)" "${COMMON[@]}" || echo "7B phase exited with an error (finished models are kept)"
else
  echo "1B gate absent or not passing: the 7B phase is not run"
fi
"${ANA[@]}" || echo "analysis failed"
echo "done $(date)"
