#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
# W8d training (notes/research/W8d_design.md, sections 4 and 10): OLMo 2 7B LoRA world models, arms P and PR, generator
# LR9, seeds 3 to 8, under B7Bt's frozen recipe: B2's runner from a clean checkout at research-B7Bt-main-frozen-2026-12-12,
# the learning rate of B7Bt's calibration gate (1e-4, checked), no midpoint scoring, and --keep-adapter (a bfloat16 copy
# of the final adapter is kept). Then the training gate (W8d checkout, CPU): adapter manifest, planner run list,
# train_gate.json. Finished runs are skipped, so a resubmission resumes. Run order: by seed, P then PR.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8d
CODE=$ROOT/code            # W8d at its freeze tag
CODE_B=$ROOT/code_b7       # B7Bt at its stage-B freeze tag
RUN=${RUN_DIR:?RUN_DIR must be set}
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$ROOT/.cache PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "RUN=$RUN host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( cd "$CODE" && test -z "$(git status --porcelain)" && git tag --points-at HEAD | grep '^research-W8d-design-frozen-' >/dev/null ) \
  || { echo "W8d checkout dirty or not at a W8d freeze tag"; exit 3; }
( cd "$CODE_B" && test -z "$(git status --porcelain)" && \
  git describe --exact-match --match "research-B7Bt-main-frozen-2026-12-12" >/dev/null ) \
  || { echo "B7Bt checkout dirty or not at research-B7Bt-main-frozen-2026-12-12"; exit 3; }
HEAD=$(cd "$CODE" && git rev-parse HEAD)
echo "W8d commit $HEAD; B7Bt code commit $(cd "$CODE_B" && git rev-parse HEAD)"
GATE_B7=/storage/ice1/2/1/gmat3/research/B7Bt/calib/gate.json
LR=$("$PY" -c "import json;g=json.load(open('$GATE_B7'));assert g['pass'] is True;print(g['lr'])")
[[ "$LR" == "1e-4" ]] || { echo "B7Bt's calibration gate gives $LR, not the frozen 1e-4"; exit 3; }
PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
[[ "$(sha256sum $PROBES | cut -d' ' -f1)" == "$(cut -d' ' -f1 $CODE_B/notes/research/B2_probes.sha256)" ]] \
  || { echo "probe file differs"; exit 3; }
BASE=allenai/OLMo-2-1124-7B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
[[ "$BPATH" == *7df9a82518afdecae4e8c026b27adccc8c1f0032 ]] || { echo "7B snapshot is not B7Bt's revision: $BPATH"; exit 3; }
RUNS=$RUN/runs/${BASE##*/}/LR9
fails=0
GUARD_MIN=${GUARD_MIN:-112}   # no run (or retry) starts after this many minutes, so the gate always runs (review I1)
cd "$CODE_B"
for SEED in 3 4 5 6 7 8; do for ARM in P PR; do
  OUT=$RUNS/$ARM/seed$SEED
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  (( SECONDS > GUARD_MIN * 60 )) && { echo "time guard: $OUT not started"; continue; }
  echo "== $(date) LR9 $ARM $SEED"
  ARGS=(--out "$OUT" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm "$ARM" --seed "$SEED" --probes "$PROBES"
        --lr "$LR" --mid-sets "" --keep-adapter)
  PYTHONPATH=$CODE_B "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null \
    || { (( SECONDS <= GUARD_MIN * 60 )) && { echo "RETRY $OUT"; PYTHONPATH=$CODE_B "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null; }; } \
    || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; break 2; }; }
done; done
echo "training done $(date), failed runs: $fails"
cd "$CODE"
PYTHONPATH=$CODE "$PY" -m wf.research.w8d.train_gate --runs "$RUNS" --probes "$PROBES" --out "$RUN/train_gate.json" \
  --manifest "$RUN/adapter_sha256.txt" --runlist-out "$RUN/runlist.txt" --commit "$HEAD" \
  --b7bt-runs /storage/ice1/2/1/gmat3/research/B7Bt/runs/OLMo-2-1124-7B/LR9 || echo "training gate crashed"
du -sh "$RUNS"
echo "done $(date)"
