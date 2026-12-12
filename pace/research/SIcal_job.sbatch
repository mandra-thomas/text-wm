#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#
# SIcal (notes/research/SIcal_design.md): one GPU worker. WORKER=A runs the candidate recipe's six seeds; WORKER=B the
# diagnostic arms. Each worker first runs its own tiny smoke run and smoke gate on its node; a failed smoke gate ends
# the worker without runs. A run starts only if EST_MIN plus RESERVE_MIN of job time remain and SIcal's GPU-hours stay
# within its cap of 3.0. A crashed run gets one more try in the same job (a second pass over the list); a run that
# finished is never repeated, and gates are never retried.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SIcal}
WORKER=${WORKER:?WORKER must be A or B}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache TOKENIZERS_PARALLELISM=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SIcal_guard.sh
TAG=$(sical_guard full) || { echo "$TAG"; exit 1; }
START=$(date +%s)
echo "=== SIcal worker ${WORKER} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
mkdir -p "$R/runs" "$R/smoke" "$R/gates"
PD=$R/probes
"$PY" scripts/research/SIcal_build_probes.py --check-dir "$PD" --expected pace/research/probes_sical.expected.json \
  || { echo "probe files differ from the frozen expectation: refused"; exit 1; }
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
RESERVE_MIN=${RESERVE_MIN:-3}
LIMIT_MIN=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'TimeLimit=[0-9:-]*' | head -1 | cut -d= -f2 \
  | awk -F'[-:]' '{ if (NF==4) print ($1*24+$2)*60+$3; else if (NF==3) print $1*60+$2; else print 0 }' || echo 0)
LIMIT_MIN=${LIMIT_MIN:-0}
minutes() { echo $(( ($(date +%s) - START) / 60 )); }
est_min() { case "$1" in RT) echo "${EST_RT:-15}";; *) echo "${EST_SHORT:-9}";; esac; }
may_start() {  # EST_MIN
  if (( LIMIT_MIN > 0 && $(minutes) + $1 + RESERVE_MIN > LIMIT_MIN )); then
    echo "job time: $(minutes) of ${LIMIT_MIN} min used: not starting another run"; return 1; fi
  "$PY" scripts/research/SIcal_budget.py --next-est-h "$(awk "BEGIN{print $1/60}")" || return 1
}
one_run() {  # RECIPE SEED OUTDIR [args]; 0 done, 1 failed, 10 refused
  local rp=$1 seed=$2 out=$3; shift 3
  if [[ -f "$out/DONE" ]]; then echo "skip $out (done)"; return 0; fi
  may_start "$(est_min "$rp")" || return 10
  echo "== $(date) $rp seed$seed"
  if "$PY" -m wf.research.sical.run_cal --recipe "$rp" --seed "$seed" --out "$out" --base "$BPATH" --base-id "$BASE" \
      --probes-dir "$PD" "$@"; then return 0; fi
  echo "RUN FAILED: $rp seed$seed"; return 1
}
case "$WORKER" in
  A) LIST=(RT:41 RT:42 RT:43 RT:44 RT:45 RT:46) ;;
  B) LIST=(R0:41 RL:41 R0:42 RL:42 R0:43 RL:43 R0:44) ;;
  *) echo "unknown worker $WORKER"; exit 1 ;;
esac
"$PY" -c "
from wf.research.sical import recipes as RC
want = ['%s:%d' % x for x in RC.ORDER['$WORKER']]
got = '${LIST[*]}'.split()
assert got == want, (got, want)
" || { echo "run list differs from recipes.ORDER: refused"; exit 1; }
# smoke: a tiny run of SI2's recipe on this node, then its gate
SM=$R/smoke/$WORKER
one_run R0 941 "$SM" --smoke || true
"$PY" scripts/research/SIcal_analysis.py smoke "$SM" "$PD" "$R/gates/smoke_$WORKER.json" \
  || { echo "SMOKE GATE FAILED (worker $WORKER): no runs"; exit 1; }
"$PY" -c "import json,sys; sys.exit(0 if json.load(open('$R/gates/smoke_$WORKER.json'))['pass'] else 1)" \
  || { echo "SMOKE GATE FAILED (worker $WORKER): no runs"; exit 1; }
run_list() {
  local spec rc
  for spec in "$@"; do
    rc=0; one_run "${spec%:*}" "${spec#*:}" "$R/runs/${spec%:*}/seed${spec#*:}" || rc=$?
    if [[ $rc == 10 ]]; then echo "stopping the list at $spec"; return 0; fi
  done
}
run_list "${LIST[@]}"
run_list "${LIST[@]}"     # one more try for a run that crashed, if time remains
echo "=== SIcal worker ${WORKER} END $(date) after $(minutes) min ==="
