#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
# W8c OLMo closed loops (notes/research/W8c_design.md, section 10): first the OLMo smoke (P then PR seed 3, both
# configurations, adapter swap) and the gate, on this GPU (deviation W8c-D1: on CPU the smoke exceeded the prepare job's
# limit); then, only if gate.json passes, B2's 24 LR9 adapters interleaved by seed, with P's route-decomposition hybrids;
# then the analysis. Does nothing unless gate.json passes at this commit. Each unit is saved when it
# finishes; a rerun skips finished units. No new unit starts after STOP_MIN minutes, leaving time for the analysis.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8c
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
STOP_MIN=${STOP_MIN:?STOP_MIN must be set}
B2RUNS=/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9
B2PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
DRPROBES=/storage/ice1/2/1/gmat3/research/DR/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=true PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
HEAD=$(git rev-parse HEAD)
T0=$(date +%s)
echo "RUN=$RUN commit $HEAD host $(hostname) $(date) stop after $STOP_MIN min"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
SHA=$CODE/pace/research/W8c_adapter_sha256.txt
rm -f "$RUN/gate.json"; rm -rf "$RUN/smoke"
printf 'P 3 w8\nP 3 voi\nPR 3 w8\nPR 3 voi\n' > "$RUN/smoke_runlist.txt"
"$PY" -m wf.research.w8c.lm --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" --b2-runs "$B2RUNS" --probes "$B2PROBES" \
    --base "$BPATH" --adapter-sha "$SHA" --n-check 24 --n-voi 4 --n-w8 10 --device cuda --dtype bf16 --bs 384 \
    --commit "$HEAD" || echo "smoke failed"
"$PY" -m wf.research.w8c.gate --smoke "$RUN/smoke" --refs "$RUN/refs" --out "$RUN/gate.json" \
    --runlist "$CODE/pace/research/W8c_runlist.txt" --adapter-sha "$SHA" --b2-runs "$B2RUNS" --commit "$HEAD" \
    || echo "gate crashed"
if ! "$PY" -c "import json,sys; g=json.load(open('$RUN/gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
  echo "gate.json absent, not passing, or from another commit: no closed loop run (the symbolic job's analysis reports)"; exit 0
fi
"$PY" -m wf.research.w8c.lm --out "$RUN/lm" --runlist "$CODE/pace/research/W8c_runlist.txt" --b2-runs "$B2RUNS" \
    --probes "$B2PROBES" --base "$BPATH" --adapter-sha "$SHA" --n-check 300 \
    --n-voi 500 --n-w8 1000 --device cuda --dtype bf16 --bs 384 --stop-at $((T0 + 60 * STOP_MIN)) --commit "$HEAD" \
    --decompose-arms P || echo "lm exited with an error (finished units are kept)"
"$PY" -m wf.research.w8c.analysis --root "$RUN" --out "$RUN/analysis" --dr-probes "$DRPROBES" --commit "$HEAD" \
    || echo "analysis failed"
echo "done $(date)"
