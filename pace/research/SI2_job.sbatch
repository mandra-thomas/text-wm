#!/bin/bash
#SBATCH --job-name=SI2-run
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#
# SI2 (notes/research/SI2_design.md). One job runs one stage; GPU stages are submitted with --gres=gpu:1 and the GPU
# constraint by SI2_submit.sh, CPU stages on ice-cpu. Variables (set as VAR=... sbatch --export=ALL ...):
#   STAGE     smoke | stage1 | stage2 | stage3 | analysis
#   R         output root (default /storage/ice1/2/1/gmat3/research/SI2)
#   SEEDS     stage2, stage3: seeds this job runs, e.g. SEEDS=0 or SEEDS=3+4+5 (plus-separated, never commas)
#   EST_MIN   expected minutes of one run (default 15): a run is started only if this much job time remains
# smoke   : at the freeze tag exactly; tokenization checks, three tiny runs, smoke gate; exits 1 if the gate fails
# stage1  : N seeds 0-2, then the stage-1 gate; exits 1 if the gate fails (downstream jobs are then cancelled)
# stage2  : for each arm in the order CON, AUX, NCON, AUXDUP, SEL, DUP, NSEL, RND: every seed of SEEDS (primary arms
#           first, so a time limit drops exploratory arms last in the order)
# stage3  : first the outcome-free release gate (no score is read; exits 1 if not released), then N and the
#           released primary arms for every seed of SEEDS
# analysis: CPU; metrics, report, SHA256SUMS (runs whatever exists)
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache TOKENIZERS_PARALLELISM=true
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SI2_guard.sh
GMODE=full; [[ "${STAGE:?}" == "smoke" ]] && GMODE=smoke
TAG=$(si2_guard "$GMODE") || { echo "$TAG"; exit 1; }
COMMIT=$(git rev-parse HEAD)
START=$(date +%s)
echo "=== SI2 ${STAGE} START $(date) host=$(hostname) commit=${COMMIT} tag=${TAG} job=${SLURM_JOB_ID:-none} SEEDS=${SEEDS:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
mkdir -p "$R/gates" "$R/runs" "$R/logs" "$R/smoke"
PROBES=$R/probes/probes_si2.jsonl
"$PY" scripts/research/SI2_build_probes.py --check "$PROBES" --expected pace/research/probes_si2.expected.json \
  || { echo "probe file differs from the frozen expectation: refused"; exit 1; }
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
LR=1e-3
EST_MIN=${EST_MIN:-15}
LIMIT_MIN=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'TimeLimit=[0-9:-]*' | head -1 | cut -d= -f2 \
  | awk -F'[-:]' '{ if (NF==4) print ($1*24+$2)*60+$3; else if (NF==3) print $1*60+$2; else print 0 }' || echo 0)

gate_pass() { "$PY" -c "import json,sys; g=json.load(open('$1')); sys.exit(0 if g.get('pass') is True else 1)" 2>/dev/null; }
time_left_ok() {
  local used=$(( ($(date +%s) - START) / 60 ))
  if (( LIMIT_MIN > 0 && used + EST_MIN > LIMIT_MIN )); then
    echo "job time: ${used} of ${LIMIT_MIN} min used, ${EST_MIN} needed: not starting another run"; return 1
  fi
  "$PY" scripts/research/SI2_budget.py --cap 10 --next-est-h "$(awk "BEGIN{print ${PARALLEL_JOBS:-1}*$EST_MIN/60}")" || return 1
}
one_run() {  # ARM SEED OUTDIR [extra args]
  local arm=$1 seed=$2 out=$3; shift 3
  [[ -f "$out/DONE" ]] && { echo "skip $out (done)"; return 0; }
  time_left_ok || return 10
  echo "== $(date) $arm seed$seed"
  "$PY" -m wf.research.si2.run2 --out "$out" --base "$BPATH" --base-id "$BASE" --arm "$arm" --seed "$seed" \
      --probes "$PROBES" --lr "$LR" "$@" || { local rc=$?; echo "RUN FAILED rc=$rc: $arm seed$seed"; return 1; }
}
run_list() {  # each "ARM SEED"; stops at a time or budget refusal, logs a failed run and goes on
  local spec arm seed rc
  for spec in "$@"; do
    arm=${spec%:*}; seed=${spec#*:}
    rc=0; one_run "$arm" "$seed" "$R/runs/$arm/seed$seed" || rc=$?
    [[ $rc == 10 ]] && { echo "stopping the list at $spec"; return 0; }
  done
  return 0
}

case "$STAGE" in
  smoke)
    SM=(--n-train 500 --n-val 100 --tokcheck)
    one_run CON 901 "$R/smoke/CON" "${SM[@]}" || true
    one_run AUX 901 "$R/smoke/AUX" "${SM[@]}" --score-sets ho || true
    one_run SEL 901 "$R/smoke/SEL" "${SM[@]}" --score-sets ho || true
    "$PY" scripts/research/SI2_gate.py smoke "$R/smoke" "$PROBES" "$R/gates/smoke_gate.json" "$COMMIT"
    gate_pass "$R/gates/smoke_gate.json" || { echo "SMOKE GATE FAILED"; exit 1; }
    ;;
  stage1)
    gate_pass "$R/gates/smoke_gate.json" || { echo "smoke gate missing or failed"; exit 1; }
    run_list N:0 N:1 N:2
    "$PY" scripts/research/SI2_gate.py stage1 "$R/runs" "$PROBES" "$R/gates/stage1_gate.json"
    gate_pass "$R/gates/stage1_gate.json" || { echo "STAGE-1 GATE FAILED: the interventions are not run"; exit 1; }
    ;;
  stage2)
    gate_pass "$R/gates/stage1_gate.json" || { echo "stage-1 gate missing or failed: no work"; exit 1; }
    L=()
    for A in CON AUX NCON AUXDUP SEL DUP NSEL RND; do for S in ${SEEDS//+/ }; do L+=("$A:$S"); done; done
    run_list "${L[@]}"
    ;;
  stage3)
    "$PY" scripts/research/SI2_gate.py stage3 "$R/runs" "$R/gates/stage1_gate.json" "$R/gates/stage3_gate.json"
    gate_pass "$R/gates/stage3_gate.json" || { echo "EXTENSION NOT RELEASED"; exit 1; }
    ARMS=$("$PY" -c "import json;print(' '.join(['N']+json.load(open('$R/gates/stage3_gate.json'))['arms']))")
    # seed by seed, so that a time limit leaves complete seed blocks
    L=(); for S in ${SEEDS//+/ }; do for A in $ARMS; do L+=("$A:$S"); done; done
    run_list "${L[@]}"
    ;;
  analysis)
    mkdir -p "$R/analysis"
    "$PY" scripts/research/SI2_analysis.py "$R/runs" "$PROBES" "$R/gates/stage1_gate.json" "$R/analysis"
    ;;
  *) echo "unknown STAGE $STAGE"; exit 2;;
esac
echo "=== SI2 ${STAGE} END $(date) after $(( ($(date +%s) - START) / 60 )) min ==="
