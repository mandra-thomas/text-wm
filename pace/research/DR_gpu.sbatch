#!/bin/bash
#SBATCH --job-name=DR-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)
#
# DR's GPU pipeline, one job (notes/research/DR_design.md, section 9). Submitted by DR_submit.sh only.
#   1. smoke: two tiny runs (rp1, rm1), the two resume paths, then the smoke gate (pipeline facts only). A smoke gate
#      that failed is never retried: the job exits without work.
#   2. seeds 0 and 1, all five arms, then the competence gate (readability and learned dynamics only; no goal effect).
#      A competence failure stops the study (scientific gate, never bypassed).
#   3. seeds 2 to 7.
# Runs go seed by seed, so a time limit loses only the last seeds. Finished runs (DONE) are skipped: resubmitting the
# same command resumes. One in-place retry per crashed run; three failed runs stop the job.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=$R/probes/probes.jsonl
REFS=$R/refs/DR_refs.json
SMOKE_GATE=$R/smoke/gate_smoke.json
COMP_GATE=$R/gate_competence.json
LR=1e-3                      # B2's learning rate
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
ARMS="rm1 rmh r0 rph rp1"
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }

# ---------------------------------------------------------------------------------------------------- 1. smoke
S=$R/smoke
if ! passes "$SMOKE_GATE"; then
  [[ -f "$SMOKE_GATE" ]] && { echo "the smoke gate failed earlier ($SMOKE_GATE): no work done"; exit 0; }
  mkdir -p "$S"
  SM=(--base "$BPATH" --base-id "$BASE" --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR")
  for ARM in rp1 rm1; do
    [[ -f "$S/$ARM/DONE" ]] || "$PY" -m wf.research.dr.run --out "$S/$ARM" --arm "$ARM" "${SM[@]}"
  done
  # a finished run that stopped before DONE must not retrain
  before=$(stat -c %Y "$S/rp1/train_log.jsonl"); rm -f "$S/rp1/DONE"
  "$PY" -m wf.research.dr.run --out "$S/rp1" --arm rp1 "${SM[@]}"
  ok1=0; [[ -f "$S/rp1/DONE" && "$before" == "$(stat -c %Y "$S/rp1/train_log.jsonl")" ]] && ok1=1
  # a run killed in the middle of final scoring, with its adapter saved, must complete without retraining
  rm -rf "$S/rm1r"; cp -r "$S/rm1" "$S/rm1r"
  rm -rf "$S/rm1r"/{DONE,run_meta.json,scores_mid.jsonl,scores_final.jsonl,config.json,train_log.jsonl}
  "$PY" -m wf.research.dr.run --out "$S/rm1r" --arm rm1 "${SM[@]}" --stop-before-scoring
  head -c 5000 "$S/rm1/scores_final.jsonl" > "$S/rm1r/scores_final.jsonl"
  before=$(stat -c %Y "$S/rm1r/train_log.jsonl")
  "$PY" -m wf.research.dr.run --out "$S/rm1r" --arm rm1 "${SM[@]}"
  ok2=0; [[ -f "$S/rm1r/DONE" && "$before" == "$(stat -c %Y "$S/rm1r/train_log.jsonl")" ]] && ok2=1
  [[ "$(wc -l < "$S/rm1r/scores_final.jsonl")" == "$(wc -l < "$S/rm1/scores_final.jsonl")" ]] || ok2=0
  [[ $ok1 == 1 && $ok2 == 1 ]] && touch "$S/RESUME_OK"
  "$PY" scripts/research/DR_analysis.py smoke-gate "$S" "$PROBES" notes/research/B2_probes.sha256 "$REFS" \
      notes/research/DR_refs.sha256 "$SMOKE_GATE" || true
  passes "$SMOKE_GATE" || { echo "smoke gate failed: no work done"; exit 0; }
fi

# ---------------------------------------------------------------------------------------------------- 2-3. main
fails=0
run_seed() {
  local SEED=$1
  for ARM in $ARMS; do
    OUT=$R/runs/$ARM/seed$SEED
    [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
    echo "== $(date) $ARM $SEED"
    ARGS=(--out "$OUT" --base "$BPATH" --base-id "$BASE" --arm "$ARM" --seed "$SEED" --probes "$PROBES" --lr "$LR")
    "$PY" -m wf.research.dr.run "${ARGS[@]}" < /dev/null || { echo "RETRY $OUT"; "$PY" -m wf.research.dr.run "${ARGS[@]}" < /dev/null; } \
      || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }
  done
}
if [[ -f "$COMP_GATE" ]] && ! passes "$COMP_GATE"; then
  echo "the competence gate did not pass earlier ($COMP_GATE): no work done"; exit 0
fi
for SEED in 0 1; do run_seed $SEED; done
if [[ ! -f "$COMP_GATE" ]]; then
  grc=0; "$PY" scripts/research/DR_analysis.py competence-gate "$R/runs" "$PROBES" "$COMP_GATE" --seeds 0 1 || grc=$?
  # status "incomplete" (an arm has no usable run among seeds 0 and 1) is an infrastructure failure: no verdict is
  # written, and the job ends as failed so that the one permitted resubmission can finish those runs
  [[ $grc == 2 || ! -f "$COMP_GATE" ]] && { echo "competence gate incomplete (infrastructure): no verdict written"; exit 1; }
fi
passes "$COMP_GATE" || { echo "competence gate: $(head -c 300 $COMP_GATE) -- stopping, no further training"; exit 0; }
for SEED in 2 3 4 5 6 7; do run_seed $SEED; done
echo "all seeds done $(date), failed runs: $fails"
du -sh "$R" || true
exit $(( fails > 0 ? 1 : 0 ))
