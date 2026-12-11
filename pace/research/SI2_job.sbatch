#!/bin/bash
#SBATCH --job-name=SI2-run
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#
# SI2 (notes/research/SI2_design.md, section 8). Variables (VAR=... sbatch --export=ALL ...):
#   STAGE    start   GPU: smoke runs, smoke gate, natural arm seeds 0-2, stage-1 gate. Exits 1 if a gate fails.
#            release CPU: if the stage-1 gate passed, submits the two stage-2 workers; otherwise writes the report.
#            blocks  GPU: worker PART (0 or 1): seed blocks in the fixed order while job time remains, then the report.
#   R        output root (default /storage/ice1/2/1/gmat3/research/SI2)
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache TOKENIZERS_PARALLELISM=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SI2_guard.sh
TAG=$(si2_guard full) || { echo "$TAG"; exit 1; }
COMMIT=$(git rev-parse HEAD)
START=$(date +%s)
echo "=== SI2 ${STAGE:?} PART=${PART:-} START $(date) host=$(hostname) commit=${COMMIT} tag=${TAG} job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
mkdir -p "$R/gates" "$R/runs" "$R/logs" "$R/smoke"
PROBES=$R/probes/probes_si2.jsonl
"$PY" scripts/research/SI2_build_probes.py --check "$PROBES" --expected pace/research/probes_si2.expected.json \
  || { echo "probe file differs from the frozen expectation: refused"; exit 1; }
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
EST_MIN=${EST_MIN:-15}      # minutes one run needs; a run starts only if this plus RESERVE_MIN remain
RESERVE_MIN=${RESERVE_MIN:-8}
LIMIT_MIN=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'TimeLimit=[0-9:-]*' | head -1 | cut -d= -f2 \
  | awk -F'[-:]' '{ if (NF==4) print ($1*24+$2)*60+$3; else if (NF==3) print $1*60+$2; else print 0 }' || echo 0)
LIMIT_MIN=${LIMIT_MIN:-0}

gate_pass() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)" 2>/dev/null; }
minutes() { echo $(( ($(date +%s) - START) / 60 )); }
may_start() {
  if (( LIMIT_MIN > 0 && $(minutes) + EST_MIN + RESERVE_MIN > LIMIT_MIN )); then
    echo "job time: $(minutes) of ${LIMIT_MIN} min used: not starting another run"; return 1
  fi
  "$PY" scripts/research/SI2_budget.py --cap 10 --next-est-h "$(awk "BEGIN{print 2*$EST_MIN/60}")" || return 1
}
one_run() {  # ARM SEED OUTDIR [extra args]; 0 done, 1 run failed, 10 refused (time or budget)
  local arm=$1 seed=$2 out=$3; shift 3
  if [[ -f "$out/DONE" ]]; then echo "skip $out (done)"; return 0; fi
  may_start || return 10
  echo "== $(date) $arm seed$seed"
  if "$PY" -m wf.research.si2.run2 --out "$out" --base "$BPATH" --base-id "$BASE" --arm "$arm" --seed "$seed" \
      --probes "$PROBES" --lr 1e-3 "$@"; then return 0; fi
  echo "RUN FAILED: $arm seed$seed"; return 1
}
run_list() {  # "ARM:SEED" ...; a failed run is logged and skipped; a refusal ends the list
  local spec rc
  for spec in "$@"; do
    rc=0; one_run "${spec%:*}" "${spec#*:}" "$R/runs/${spec%:*}/seed${spec#*:}" || rc=$?
    if [[ $rc == 10 ]]; then echo "stopping the list at $spec"; return 0; fi
  done
  return 0
}
report() {  # written beside, then swapped in, so two workers cannot interleave; a failure does not fail the job
  local tmp="$R/analysis.tmp.${SLURM_JOB_ID:-x}"
  rm -rf "$tmp"
  if "$PY" scripts/research/SI2_analysis.py "$R/runs" "$PROBES" "$R/gates/stage1_gate.json" "$tmp"; then
    mkdir -p "$R/analysis"; cp -f "$tmp"/* "$R/analysis/"; rm -rf "$tmp"
  else echo "REPORT FAILED (rerun: STAGE=report)"; fi
}

case "$STAGE" in
  start)
    SM=(--n-train 500 --n-val 100 --tokcheck)
    one_run CON 901 "$R/smoke/CON" "${SM[@]}" || true
    one_run AUX 901 "$R/smoke/AUX" "${SM[@]}" --score-sets ho || true
    one_run SEL 901 "$R/smoke/SEL" "${SM[@]}" --score-sets ho || true
    "$PY" scripts/research/SI2_gate.py smoke "$R/smoke" "$PROBES" "$R/gates/smoke_gate.json" "$COMMIT"
    gate_pass "$R/gates/smoke_gate.json" || { echo "SMOKE GATE FAILED"; exit 1; }
    run_list N:0 N:1 N:2
    run_list N:0 N:1 N:2      # one more try for a run that crashed; finished runs are skipped
    "$PY" scripts/research/SI2_gate.py stage1 "$R/runs" "$PROBES" "$R/gates/stage1_gate.json"
    gate_pass "$R/gates/stage1_gate.json" || { echo "STAGE-1 GATE FAILED: the interventions are not run"; exit 1; }
    ;;
  release)
    rc=0; "$PY" scripts/research/SI2_release.py "$R" || rc=$?
    report      # always: if the workers never start, this is the only report
    exit "$rc"
    ;;
  blocks)
    gate_pass "$R/gates/stage1_gate.json" || { echo "stage-1 gate missing or failed: no work"; exit 1; }
    ORDER=$("$PY" scripts/research/SI2_gate.py order "$R/gates/stage1_gate.json" "${PART:?}")
    echo "order: $ORDER"
    # shellcheck disable=SC2086
    run_list $ORDER
    # shellcheck disable=SC2086
    run_list $ORDER           # one more try for a run that crashed, if time remains
    report
    ;;
  report) report ;;
  *) echo "unknown STAGE $STAGE"; exit 2;;
esac
echo "=== SI2 ${STAGE} END $(date) after $(minutes) min ==="
