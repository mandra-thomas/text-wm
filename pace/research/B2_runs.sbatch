#!/bin/bash
#SBATCH --job-name=B2-runs
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)
#
# B2 training and scoring runs (notes/research/B2_design.md, section 10). Submitted by B2_submit_chain.sh only.
#   STAGE=smoke   five tiny runs, B's frozen trainer on one of them, the finished-run resume path, then the smoke gate
#   STAGE=1       seeds in SEEDS (space separated); does nothing unless the smoke gate passed
#   STAGE=2       the seeds listed in the screening gate's run_seeds_stage2 (9 to 14, then any unfinished stage-1 seed);
#                 does nothing unless that gate passed
# Seeds run in order, each with both generators and the four arms, so a job cut by its time limit loses only its last
# seeds. Finished runs (DONE) are skipped, so resubmitting the same command resumes.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B2
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
echo "stage ${STAGE:?} commit $(git rev-parse HEAD) seeds ${SEEDS:-}"
PROBES=$R/probes/probes.jsonl
SMOKE_GATE=$R/smoke/gate_smoke.json
EXPAND_GATE=$R/gate_expand.json
LR=1e-3                      # B's learning rate (its gate.json), kept for the replication
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }

if [[ "$STAGE" == smoke ]]; then
  S=$R/smoke; mkdir -p "$S"
  for ARM in P PR S Q PRm; do
    KEEP=""; [[ "$ARM" == P ]] && KEEP="--keep-adapter"
    [[ -f "$S/$ARM/DONE" ]] || "$PY" -m wf.research.b2.run --out "$S/$ARM" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm "$ARM" \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" $KEEP
  done
  # B's frozen trainer on the same small job (val loss must match), no scoring; its adapters are removed afterwards
  [[ -f "$S/P_frozenB/DONE" ]] || "$PY" -m wf.research.house.run --out "$S/P_frozenB" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm P \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" --no-score
  rm -rf "$S/P_frozenB/adapter_mid" "$S/P_frozenB/adapter_final"
  # a finished run that stopped before DONE must not retrain
  before=$(stat -c %Y "$S/S/train_log.jsonl"); rm -f "$S/S/DONE"
  "$PY" -m wf.research.b2.run --out "$S/S" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm S \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR"
  [[ -f "$S/S/DONE" && "$before" == "$(stat -c %Y "$S/S/train_log.jsonl")" ]] || { echo "resume path failed"; exit 4; }
  # a run killed in the middle of final scoring, with its float32 adapter saved, must complete without retraining
  rm -rf "$S/Qr"; cp -r "$S/Q" "$S/Qr"; rm -rf "$S/Qr"/{DONE,run_meta.json,scores_mid.jsonl,scores_final.jsonl,config.json,train_log.jsonl}
  "$PY" -m wf.research.b2.run --out "$S/Qr" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm Q \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" --stop-before-scoring
  head -c 5000 "$S/Q/scores_final.jsonl" > "$S/Qr/scores_final.jsonl"
  before=$(stat -c %Y "$S/Qr/train_log.jsonl")
  "$PY" -m wf.research.b2.run --out "$S/Qr" --base "$BPATH" --base-id "$BASE" --gen LR9 --arm Q \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR"
  [[ -f "$S/Qr/DONE" && "$before" == "$(stat -c %Y "$S/Qr/train_log.jsonl")" ]] || { echo "mid-scoring resume failed"; exit 4; }
  "$PY" scripts/research/B2_smoke_gate.py "$S" "$PROBES" notes/research/B2_probes.sha256 "$SMOKE_GATE"
  exit 0
fi

passes "$SMOKE_GATE" || { echo "smoke gate absent or not passing: no work done"; exit 0; }
if [[ "$STAGE" == 2 ]]; then
  passes "$EXPAND_GATE" || { echo "screening gate absent or not passing: no work done"; exit 0; }
  SEEDS=$("$PY" -c "import json;print(*json.load(open('$EXPAND_GATE'))['run_seeds_stage2'])")
  echo "stage-2 seeds from the screening gate: $SEEDS"
fi
fails=0
# the exposure-matched control PRm runs after all main arms of the job, on stage-1 seeds only
RUN_LINES=""
for SEED in $SEEDS; do for GEN in LR1 LR9; do for ARM in P PR S Q; do RUN_LINES+="$GEN $ARM $SEED"$'\n'; done; done; done
for SEED in $SEEDS; do if [[ $SEED -le 8 ]]; then for GEN in LR1 LR9; do RUN_LINES+="$GEN PRm $SEED"$'\n'; done; fi; done
while read -r GEN ARM SEED; do
      [[ -z "$GEN" ]] && continue
      OUT=$R/runs/${BASE##*/}/$GEN/$ARM/seed$SEED
      [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
      KEEP=""; [[ "$ARM" == P || "$ARM" == PR ]] && KEEP="--keep-adapter"
      echo "== $(date) $GEN $ARM $SEED"
      ARGS=(--out "$OUT" --base "$BPATH" --base-id "$BASE" --gen "$GEN" --arm "$ARM" --seed "$SEED" --probes "$PROBES" --lr "$LR" $KEEP)
      # one in-place retry of a crashed run (it resumes); a second failure is logged and the next run goes on, but
      # three failed runs mean something systematic, so the job stops spending
      "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null || { echo "RETRY $OUT"; "$PY" -m wf.research.b2.run "${ARGS[@]}" < /dev/null; } \
        || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }
done <<< "$RUN_LINES"
echo "all seeds done $(date), failed runs: $fails"
exit $(( fails > 0 ? 1 : 0 ))
