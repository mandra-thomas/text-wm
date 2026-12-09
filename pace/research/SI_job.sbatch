#!/bin/bash
#SBATCH --job-name=SI-pilot
#SBATCH --no-requeue
#SBATCH --nice=2500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)
#
# Selective-invariance GPU pilot (notes/research/selective_invariance_design.md, v2 section 11). One job runs one
# stage. Variables (set by SI_submit.sh as VAR=... sbatch --export=ALL ...):
#   STAGE    smoke | stage1 | stage2
#   R        output root (default /storage/ice1/2/1/gmat3/research/SI)
#   RUNLIST  stage2 only: one run per line, "ARM SEED"
# smoke : at the freeze tag exactly; tokenization check and two tiny runs; writes $R/gates/smoke_gate.json
# stage1: needs a passing smoke gate from the tag's commit; learning-rate runs (N, HP seed 900, three rates, no
#         scoring), then N on seeds 0-2 at the chosen rate; writes $R/gates/lr.json and $R/gates/stage1_gate.json
# stage2: needs a passing stage-1 gate; the runs of RUNLIST, in order (core first; if the budget or the deadline
#         stops a list, the last runs are dropped: DUPX first, then SELX, then NSEL@1). A failed run is logged and
#         the list goes on.
# Before every run: the deadline (2026-12-15 12:00 America/New_York) and the 15 GPU-hour cap are checked.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SI_guard.sh
GMODE=full; [[ "${STAGE:?}" == "smoke" ]] && GMODE=smoke
TAG=$(si_guard "$GMODE") || { echo "$TAG"; exit 0; }
COMMIT=$(git rev-parse HEAD)
echo "=== SI ${STAGE} START $(date) host=$(hostname) commit=${COMMIT} tag=${TAG} job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
mkdir -p "$R/gates" "$R/runs" "$R/logs"
PROBES=$R/probes/probes_pilot.jsonl
# the expected probe hash is committed in the tagged tree (confirming review m3), not written beside the file
"$PY" scripts/research/SI_build_probes.py --check "$PROBES" --expected pace/research/probes_pilot.expected.json \
  || { echo "probe file differs from the frozen expectation: refused"; exit 0; }
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
DEADLINE=$(TZ=America/New_York date -d '2026-12-15 12:00' +%s)
EST_H=${EST_H:-0.5}

# one_run returns 10 when the deadline or the budget refuses to start a run (stop the list), 0 when the run finished
# or was already done, and the run's own nonzero code when it failed (log it and go on; confirming review m2)
ok_to_start() {
  local now; now=$(date +%s)
  if (( now + 1800 > DEADLINE )); then echo "deadline: not starting another run"; return 1; fi
  "$PY" scripts/research/SI_budget.py --cap 15 --next-est-h "$(awk "BEGIN{print 3*$EST_H}")" || return 1  # three stage-2 jobs may each start one run
  return 0
}
gate_pass() { "$PY" -c "import json,sys; g=json.load(open('$1')); sys.exit(0 if g.get('pass') is True ${2:+and g.get('commit')=='$2'} else 1)"; }
one_run() {  # ARM SEED OUTDIR [extra]
  local arm=$1 seed=$2 out=$3; shift 3
  [[ -f "$out/DONE" ]] && { echo "skip $out"; return 0; }
  ok_to_start || return 10
  echo "== $(date) $arm seed$seed $*"
  "$PY" -m wf.research.si.run --out "$out" --base "$BPATH" --base-id "$BASE" --arm "$arm" --seed "$seed" \
      --probes "$PROBES" "$@" || { local rc=$?; echo "RUN FAILED rc=$rc: $arm seed$seed"; return $rc; }
}
run_or_stop() {  # like one_run; returns 1 only on a deadline or budget refusal
  local rc=0; one_run "$@" || rc=$?
  [[ $rc == 10 ]] && return 1
  return 0
}

case "$STAGE" in
  smoke)
    for ARM in SEL NSEL@0.25; do
      run_or_stop "$ARM" 901 "$R/smoke/$ARM" --lr 3e-4 --n-train 500 --n-val 100 --epochs 1 --tokcheck || break
    done
    "$PY" scripts/research/SI_gate.py smoke "$R/smoke" "$R/gates/smoke_gate.json" "$COMMIT"
    ;;
  stage1)
    gate_pass "$R/gates/smoke_gate.json" "$(git rev-list -n 1 "$TAG")" || { echo "smoke gate missing or failed: no work"; exit 0; }
    for LR in 1e-4 3e-4 1e-3; do
      run_or_stop N 900 "$R/hp/lr$LR" --lr "$LR" --no-score || exit 0
    done
    "$PY" scripts/research/SI_gate.py lr "$R/hp" "$R/gates/lr.json"
    LRSEL=$("$PY" -c "import json;print(json.load(open('$R/gates/lr.json'))['lr'])")
    for SEED in 0 1 2; do
      run_or_stop N "$SEED" "$R/runs/N/seed$SEED" --lr "$LRSEL" || exit 0
    done
    "$PY" scripts/research/SI_gate.py stage1 "$R/runs" "$PROBES" "$R/gates/stage1_gate.json"
    ;;
  stage2)
    gate_pass "$R/gates/stage1_gate.json" || { echo "stage-1 gate missing or failed: no work"; exit 0; }
    LRSEL=$("$PY" -c "import json;print(json.load(open('$R/gates/lr.json'))['lr'])")
    while read -r ARM SEED; do
      [[ -z "${ARM}" || "${ARM}" == \#* ]] && continue
      run_or_stop "$ARM" "$SEED" "$R/runs/$ARM/seed$SEED" --lr "$LRSEL" || break
    done < "${RUNLIST:?}"
    ;;
  *) echo "unknown STAGE $STAGE"; exit 2;;
esac
echo "=== SI ${STAGE} END $(date) ==="
