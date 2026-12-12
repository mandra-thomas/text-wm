#!/bin/bash
#SBATCH --job-name=SI2c-all
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#
# SI2c (notes/research/SI2c_design.md): one GPU job. Smoke (one tiny run per support level) and its gate; then the
# natural arm at the two tested levels (L0 and L2) for seeds 30, 31, 32, then the intermediate level L1; then the
# report. The gate needs all three seeds of a level, so the tested levels go first (review_SI2c_2026-12-12, point 1). A run starts only if EST_MIN
# plus RESERVE_MIN of job time remain and the SI2c GPU-hours stay within 2.5. A crashed run gets one more try.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2c}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache TOKENIZERS_PARALLELISM=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SI2c_guard.sh
TAG=$(si2c_guard full) || { echo "$TAG"; exit 1; }
START=$(date +%s)
echo "=== SI2c START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
mkdir -p "$R/runs" "$R/smoke" "$R/gates" "$R/analysis"
PROBES=$R/probes/probes_si2.jsonl
"$PY" scripts/research/SI2_build_probes.py --check "$PROBES" --expected pace/research/probes_si2.expected.json \
  || { echo "probe file differs from the frozen expectation: refused"; exit 1; }
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
EST_MIN=${EST_MIN:-14}
RESERVE_MIN=${RESERVE_MIN:-6}
LIMIT_MIN=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'TimeLimit=[0-9:-]*' | head -1 | cut -d= -f2 \
  | awk -F'[-:]' '{ if (NF==4) print ($1*24+$2)*60+$3; else if (NF==3) print $1*60+$2; else print 0 }' || echo 0)
LIMIT_MIN=${LIMIT_MIN:-0}
minutes() { echo $(( ($(date +%s) - START) / 60 )); }
may_start() {
  if (( LIMIT_MIN > 0 && $(minutes) + EST_MIN + RESERVE_MIN > LIMIT_MIN )); then
    echo "job time: $(minutes) of ${LIMIT_MIN} min used: not starting another run"; return 1; fi
  "$PY" scripts/research/SI2c_budget.py --next-est-h "$(awk "BEGIN{print $EST_MIN/60}")" || return 1
}
one_run() {  # LEVEL SEED OUTDIR [args]; 0 done, 1 failed, 10 refused
  local lv=$1 seed=$2 out=$3; shift 3
  if [[ -f "$out/DONE" ]]; then echo "skip $out (done)"; return 0; fi
  may_start || return 10
  echo "== $(date) $lv seed$seed"
  if "$PY" -m wf.research.si2c.run_c --level "$lv" --out "$out" --base "$BPATH" --base-id "$BASE" --seed "$seed" \
      --probes "$PROBES" --lr 1e-3 "$@"; then return 0; fi
  echo "RUN FAILED: $lv seed$seed"; return 1
}
run_list() {
  local spec rc
  for spec in "$@"; do
    rc=0; one_run "${spec%:*}" "${spec#*:}" "$R/runs/${spec%:*}/seed${spec#*:}" --score-sets sup,ho,nm_sup,nm_ho || rc=$?
    if [[ $rc == 10 ]]; then echo "stopping the list at $spec"; return 0; fi
  done
}
report() {
  "$PY" scripts/research/SI2c_analysis.py report "$R/runs" "$PROBES" "$R/analysis" || echo "REPORT FAILED"
}
for LV in L0 L1 L2; do
  one_run "$LV" 931 "$R/smoke/$LV" --n-train 300 --n-val 60 --tokcheck --score-sets ho || true
done
"$PY" scripts/research/SI2c_analysis.py smoke "$R/smoke" "$PROBES" "$R/gates/smoke_gate.json"
"$PY" -c "import json,sys; sys.exit(0 if json.load(open('$R/gates/smoke_gate.json'))['pass'] else 1)" \
  || { echo "SMOKE GATE FAILED"; report; exit 1; }
TESTED=(L0:30 L2:30 L0:31 L2:31 L0:32 L2:32)
run_list "${TESTED[@]}"
run_list "${TESTED[@]}"     # one more try for a run that crashed, if time remains
MIDDLE=(L1:30 L1:31 L1:32)
run_list "${MIDDLE[@]}"
run_list "${MIDDLE[@]}"
report
echo "=== SI2c END $(date) after $(minutes) min ==="
