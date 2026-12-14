#!/bin/bash
#SBATCH --job-name=DR2-calib
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)
#
# DR2 calibration (notes/research/DR2_design.md, section 9). Submitted by DR2_submit.sh only.
#   1. smoke: a tiny shared start (A) and two tiny arms (rp1, rm1) continuing from it, the resume paths, the smoke gate.
#   2. calibration seeds 200-205: the shared goal-free start A, then the uncoupled arm r0 at B2's stage-B learning rate
#      (C1, 1e-3), on the calibration probe file (probe seed 2030, independent of the main probes). The gate reads
#      neutral-line competence only. If C1 passes, it is chosen; otherwise the same seeds continue under C2 (3e-4) and the
#      gate chooses among both. A failed calibration is never retried; "incomplete" (infrastructure) writes no verdict.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR2
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR2-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR2 freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=$R/probes/probes.jsonl; CPROBES=$R/probes/probes_calib.jsonl; REFS=$R/probes/DR2_refs.json
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
RUN() { "$PY" -m wf.research.dr2.run --base "$BPATH" --base-id "$BASE" "$@" < /dev/null; }
retry() { RUN "$@" || { echo "RETRY $*"; RUN "$@"; }; }

# ---------------------------------------------------------------------------------------------------- 1. smoke
S=$R/smoke
if ! passes "$S/gate_smoke.json"; then
  [[ -f "$S/gate_smoke.json" ]] && { echo "the smoke gate failed earlier: no work done"; exit 1; }
  mkdir -p "$S"
  TINY=(--seed 951 --probes "$CPROBES" --n-train 500 --n-val 100 --epochs 1 --lr 1e-3 --ckpt-fracs 0.5)
  [[ -f "$S/A/DONE" ]] || RUN --stage A --out "$S/A" "${TINY[@]}"
  for ARM in rp1 rm1; do
    [[ -f "$S/$ARM/DONE" ]] || RUN --stage B --init "$S/A/adapter_final_bf16" --arm "$ARM" --out "$S/$ARM" "${TINY[@]}"
  done
  # a finished run that stopped before DONE must not retrain
  before=$(stat -c %Y "$S/rp1/train_log.jsonl"); rm -f "$S/rp1/DONE"
  RUN --stage B --init "$S/A/adapter_final_bf16" --arm rp1 --out "$S/rp1" "${TINY[@]}"
  ok1=0; [[ -f "$S/rp1/DONE" && "$before" == "$(stat -c %Y "$S/rp1/train_log.jsonl")" ]] && ok1=1
  # a run killed during final scoring, with its adapter saved, must finish scoring without retraining
  rm -rf "$S/rm1r"
  RUN --stage B --init "$S/A/adapter_final_bf16" --arm rm1 --out "$S/rm1r" "${TINY[@]}" --stop-before-scoring
  head -c 5000 "$S/rm1/scores_final.jsonl" > "$S/rm1r/scores_final.jsonl"
  before=$(stat -c %Y "$S/rm1r/train_log.jsonl")
  RUN --stage B --init "$S/A/adapter_final_bf16" --arm rm1 --out "$S/rm1r" "${TINY[@]}"
  ok2=0; [[ -f "$S/rm1r/DONE" && "$before" == "$(stat -c %Y "$S/rm1r/train_log.jsonl")" ]] && ok2=1
  [[ "$(wc -l < "$S/rm1r/scores_final.jsonl")" == "$(wc -l < "$S/rm1/scores_final.jsonl")" ]] || ok2=0
  [[ $ok1 == 1 && $ok2 == 1 ]] && touch "$S/RESUME_OK"
  "$PY" scripts/research/DR2_analysis.py smoke-gate "$S" "$PROBES" notes/research/DR2_probes.sha256 "$REFS" \
      notes/research/DR2_refs.sha256 "$CPROBES" "$S/gate_smoke.json" || true
  passes "$S/gate_smoke.json" || { echo "smoke gate failed: no work done"; exit 1; }
  rm -rf "$S"/*/adapter_final_bf16          # smoke adapters are not kept
fi

# ---------------------------------------------------------------------------------------------------- 2. calibration
C=$R/calib
[[ -f $R/gate_calib.json ]] && { echo "calibration verdict exists: $(head -c 200 $R/gate_calib.json)"; exit 0; }
for SEED in 200 201 202 203 204 205; do
  [[ -f "$C/A/seed$SEED/DONE" ]] || retry --stage A --out "$C/A/seed$SEED" --seed $SEED --probes "$CPROBES" \
      --n-train 80000 --epochs 1 --lr 1e-3 --ckpt-fracs || echo "FAILED A $SEED"
done
calib() {   # $1 config, $2 stage-B learning rate
  for SEED in 200 201 202 203 204 205; do
    [[ -f "$C/A/seed$SEED/DONE" ]] || continue
    [[ -f "$C/B/$1/seed$SEED/DONE" ]] || retry --stage B --init "$C/A/seed$SEED/adapter_final_bf16" --arm r0 \
        --out "$C/B/$1/seed$SEED" --seed $SEED --probes "$CPROBES" --lr $2 --ckpt-fracs || echo "FAILED $1 $SEED"
  done
}
status_of() { "$PY" -c "import json;print(json.load(open('$1'))['status'])"; }
calib C1 1e-3
grc=0; "$PY" scripts/research/DR2_analysis.py calib-gate "$C" "$CPROBES" "$C/gate_C1.json" --configs C1 || grc=$?
# exit codes: 0 pass, 10 failed (a verdict), 2 incomplete (infrastructure, no verdict), anything else a crash
if [[ $grc == 0 ]]; then
  cp "$C/gate_C1.json" $R/gate_calib.json
elif [[ $grc == 10 && "$(status_of "$C/gate_C1.json")" == "calibration failed (stage A)" ]]; then
  cp "$C/gate_C1.json" $R/gate_calib.json             # no configuration can pass: C2 is not run
elif [[ $grc == 10 ]]; then
  calib C2 3e-4
  grc=0; "$PY" scripts/research/DR2_analysis.py calib-gate "$C" "$CPROBES" $R/gate_calib.json || grc=$?
  [[ $grc == 0 || $grc == 10 ]] || { echo "calibration gate incomplete or crashed (exit $grc): no verdict written"; exit 1; }
else
  echo "calibration gate under C1 incomplete or crashed (exit $grc): no verdict written"; exit 1
fi
[[ -f $R/gate_calib.json ]] || { echo "no calibration verdict file"; exit 1; }
rm -rf "$C"/A/seed*/adapter_final_bf16 "$C"/B/*/seed*/adapter_final_bf16     # calibration adapters are not kept
echo "calibration verdict: $(head -c 300 $R/gate_calib.json)"
du -sh "$R" || true
