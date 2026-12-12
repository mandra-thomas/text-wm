#!/bin/bash
#SBATCH --job-name=FAM-runs
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#
# FAM training and scoring (notes/research/FAM_design.md, section 11). Submitted by FAM_submit_chain.sh only.
#   STAGE=calib  the backbone fetched to node-local /tmp (pinned revision, SHA-256 checked); B2's smoke with this
#                backbone and B2's smoke gate (unchanged); the three calibration runs (S, LR9, seed 900); the untrained
#                backbones scored (exploratory); then the calibration gate. A failed gate exits non-zero, so Slurm
#                cancels the main job.
#   STAGE=main   does nothing unless both gates passed; the planned runs (wf.research.fam.plan) in order; before each
#                run it checks that the run fits in the job's remaining time and otherwise stops (MAIN_END "time
#                budget"). Finished runs (DONE) are skipped, so resubmitting the same command resumes.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/FAM
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/fam_${SLURM_JOB_ID:-local}
# A stable path for the backbone, so that a run's recorded --base is the same in every job and a resubmitted job
# can resume an interrupted run (review finding 3). It is a symlink into this job's node-local download.
STABLE=/tmp/fam_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout: refused"; exit 3; }
TAG=$(git describe --tags --exact-match --match 'research-FAM-design-frozen-*' HEAD 2>/dev/null) || { echo "HEAD is not at a FAM freeze tag: refused"; exit 3; }
echo "stage ${STAGE:?} tag $TAG commit $(git rev-parse HEAD) host $(hostname) job ${SLURM_JOB_ID:-} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=$R/probes/probes.jsonl
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs from B2's hash"; exit 3; }
SMOKE_GATE=$R/smoke/gate_smoke.json
CAL_GATE=$R/cal/calib_gate.json
BASE_ID=Qwen/Qwen3-1.7B-Base
BDIR=$("$PY" -c "from wf.research.fam.config import BASE_DIR; print(BASE_DIR)")
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }

fetch() {   # the only step with the Hub reachable; the token is never printed; one retry for an infrastructure failure
  mkdir -p "$LOCAL/hub"
  local rc=0 out
  out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
        "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  if [[ $rc -eq 75 ]]; then
    echo "RETRY fetch (infrastructure, exit 75) $(date)" | tee -a "$R/logs/retries.log"
    rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"; rc=0
    out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
          "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  fi
  if [[ $rc -eq 2 ]]; then   # revision or SHA-256 mismatch: a provenance stop, never retried (confirming review 2)
    echo "{\"job\": \"${SLURM_JOB_ID:-}\", \"time\": \"$(date +%FT%T)\"}" > "$R/STOP_PROVENANCE"
    echo "backbone provenance check failed: stop"; exit 2
  fi
  [[ $rc -eq 0 ]] || { echo "fetch failed (exit $rc)"; exit $rc; }
  echo "$out" | head -n -1
  ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
  SNAP=$STABLE
  mkdir -p "$R/fetch"; cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
}
fetch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RETRIED=0
run() {     # one wf.research.b2.run invocation with one in-place retry (it resumes); RETRIED says whether it was needed
  RETRIED=0
  "$PY" -m wf.research.b2.run "$@" < /dev/null && return 0
  RETRIED=1; echo "RETRY $*" | tee -a "$R/logs/retries.log"
  "$PY" -m wf.research.b2.run "$@" < /dev/null
}
job_end_epoch() {
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + ${1:-3600} )); fi
}

if [[ "$STAGE" == calib ]]; then
  # --- B2's smoke, unchanged except for the backbone (B2_runs.sbatch, STAGE=smoke) ---
  S=$R/smoke; mkdir -p "$S"; LR=1e-3
  for ARM in P PR S Q PRm; do
    KEEP=""; [[ "$ARM" == P ]] && KEEP="--keep-adapter"
    [[ -f "$S/$ARM/DONE" ]] || "$PY" -m wf.research.b2.run --out "$S/$ARM" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm "$ARM" \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" $KEEP
  done
  [[ -f "$S/P_frozenB/DONE" ]] || "$PY" -m wf.research.house.run --out "$S/P_frozenB" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm P \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" --no-score
  rm -rf "$S/P_frozenB/adapter_mid" "$S/P_frozenB/adapter_final"
  before=$(stat -c %Y "$S/S/train_log.jsonl"); rm -f "$S/S/DONE"
  "$PY" -m wf.research.b2.run --out "$S/S" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm S \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR"
  [[ -f "$S/S/DONE" && "$before" == "$(stat -c %Y "$S/S/train_log.jsonl")" ]] || { echo "resume path failed"; exit 4; }
  rm -rf "$S/Qr"; cp -r "$S/Q" "$S/Qr"; rm -rf "$S/Qr"/{DONE,run_meta.json,scores_mid.jsonl,scores_final.jsonl,config.json,train_log.jsonl}
  "$PY" -m wf.research.b2.run --out "$S/Qr" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm Q \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR" --stop-before-scoring
  head -c 5000 "$S/Q/scores_final.jsonl" > "$S/Qr/scores_final.jsonl"
  before=$(stat -c %Y "$S/Qr/train_log.jsonl")
  "$PY" -m wf.research.b2.run --out "$S/Qr" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm Q \
      --seed 951 --probes "$PROBES" --n-train 500 --n-val 100 --epochs 1 --lr "$LR"
  [[ -f "$S/Qr/DONE" && "$before" == "$(stat -c %Y "$S/Qr/train_log.jsonl")" ]] || { echo "mid-scoring resume failed"; exit 4; }
  "$PY" scripts/research/B2_smoke_gate.py "$S" "$PROBES" notes/research/B2_probes.sha256 "$SMOKE_GATE"
  # --- calibration: S, LR9, seed 900, at each rate of the grid, full size, no midpoint scoring ---
  for LR in $("$PY" -c "from wf.research.fam.config import LR_GRID; print(*LR_GRID)"); do
    D=$R/cal/lr$LR
    [[ -f "$D/DONE" ]] || run --out "$D" --base "$SNAP" --base-id "$BASE_ID" --gen LR9 --arm S --seed 900 --probes "$PROBES" \
      --lr "$LR" --mid-sets "" || echo "calibration run at $LR failed twice: the gate will report the calibration incomplete (infrastructure)"
  done
  # --- the calibration gate, before anything exploratory (exit 1: competence failed; 75: incomplete) ---
  crc=0
  "$PY" scripts/research/FAM_calibrate.py "$R/cal" "$PROBES" "$CAL_GATE" --fetch-record "$LOCAL/hub/fetch_record.json" || crc=$?
  # --- exploratory: the untrained backbones on every probe (read only by the final analysis), only in the time left,
  #     so that it can never push this job past its limit and cancel the main job ---
  LEFT=$(( $(job_end_epoch 600) - $(date +%s) - 120 ))
  OPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])" 2>/dev/null) || OPATH=""
  for SPEC in "$BDIR|$SNAP" "OLMo-2-0425-1B|$OPATH"; do
    NAME=${SPEC%%|*}; BP=${SPEC#*|}
    LEFT=$(( $(job_end_epoch 600) - $(date +%s) - 120 ))
    if [[ -n "$BP" && $LEFT -gt 180 ]]; then
      timeout "$LEFT" "$PY" scripts/research/FAM_score_base.py --base "$BP" --name "$NAME" --probes "$PROBES" \
        --out "$R/base_scores/$NAME" || echo "base scoring of $NAME failed or ran out of time (exploratory)"
    else
      echo "base scoring of $NAME skipped (path '$BP', ${LEFT}s left; exploratory)"
    fi
  done
  exit $crc
fi

[[ "$STAGE" == main ]] || { echo "unknown stage"; exit 2; }
passes "$SMOKE_GATE" || { echo "smoke gate absent or not passing: no work done"; exit 0; }
passes "$CAL_GATE" || { echo "calibration gate absent or not passing: no work done"; exit 0; }
PLAN=$("$PY" -m wf.research.fam.plan "$CAL_GATE")
echo "planned runs: $(echo "$PLAN" | wc -l)"; echo "$PLAN"
END_EPOCH=$(job_end_epoch 21600)
echo "job end $(date -d @"$END_EPOCH")"
# First estimate of a run's duration: the longest calibration run (same size, same backbone), else 420 s; after the
# first full run of this job, the longest full run of this job (a resumed or retried run is not timed)
EST=$("$PY" -c "import json;v=json.load(open('$CAL_GATE')).get('run_wall_sec');print(int(v) if v else 420)")
echo "initial run estimate ${EST}s"
MEASURED=0
fails=0; reason=complete; NOT_STARTED=()
while read -r SET GEN ARM SEED LR; do
  [[ -z "$SET" ]] && continue
  ROOT=$R/runs; [[ "$SET" == alt ]] && ROOT=$R/runs_alt
  OUT=$ROOT/$BDIR/$GEN/$ARM/seed$SEED
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  if [[ "$reason" != complete ]]; then NOT_STARTED+=("$SET/$GEN/$ARM/seed$SEED"); continue; fi
  LEFT=$(( END_EPOCH - $(date +%s) ))
  if (( LEFT < EST * 115 / 100 + 60 )); then
    echo "time budget: ${LEFT}s left, a run is estimated at ${EST}s: stopping before $OUT"
    reason="time budget"; NOT_STARTED+=("$SET/$GEN/$ARM/seed$SEED"); continue
  fi
  KEEP=""; [[ "$SET" == main && ( "$ARM" == P || "$ARM" == PR ) && ( "$SEED" == 3 || "$SEED" == 4 ) ]] && KEEP="--keep-adapter"
  echo "== $(date) $SET $GEN $ARM $SEED lr $LR"
  T0=$(date +%s); FULL=1; [[ -d "$OUT/adapter_final" ]] && FULL=0     # a resumed run (scoring only) is not timed
  if run --out "$OUT" --base "$SNAP" --base-id "$BASE_ID" --gen "$GEN" --arm "$ARM" --seed "$SEED" --probes "$PROBES" \
       --lr "$LR" --mid-sets "" $KEEP; then
    DUR=$(( $(date +%s) - T0 ))
    if (( FULL && ! RETRIED )); then
      if (( MEASURED == 0 )); then EST=$DUR; MEASURED=1; elif (( DUR > EST )); then EST=$DUR; fi
    fi
  else
    echo "FAILED $OUT"; fails=$((fails+1))
    if (( fails >= 3 )); then echo "three failed runs: stopping"; reason=failures; fi
  fi
done <<< "$PLAN"
"$PY" - "$R/MAIN_END" "$reason" "$fails" "${SLURM_JOB_ID:-}" "${NOT_STARTED[@]+"${NOT_STARTED[@]}"}" <<'PYEOF'
import json, sys, time
out, reason, fails, job, rest = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
json.dump({"reason": reason, "failed_runs": fails, "job": job, "not_started": rest,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(out, "w"), indent=1)
PYEOF
echo "main job end: $reason, failed runs $fails, not started ${#NOT_STARTED[@]} $(date)"
[[ "$reason" == failures ]] && exit 5
exit $(( fails > 0 ? 1 : 0 ))
