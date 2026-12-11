#!/bin/bash
#SBATCH --job-name=W8-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# W8 CPU stages (design section 10). MODE is one of sim, offline, smoke, gate, analysis. Submit with
#   MODE=sim ... sbatch -A coc -q coc-ice -p ice-cpu -t 1:00:00 --nice=600 --export=ALL -J W8-sim pace/research/W8_cpu.sbatch
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
B=/storage/ice1/2/1/gmat3/research/B
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=1
cd "$CODE"
echo "MODE=$MODE RUN=$RUN commit $(git rev-parse HEAD) host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} $(date)"
if [[ "${ALLOW_DIRTY:-0}" != 1 ]]; then
  test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
fi
mkdir -p "$RUN"
case "$MODE" in
  sim)
    "$PY" -m wf.research.w8.sim --out "$RUN/sim" --n-curve "${N_CURVE:-10000}" --n-ref 2000 --procs "$SLURM_CPUS_PER_TASK" ;;
  offline)
    "$PY" -m wf.research.w8.offline --out "$RUN/offline" --b-runs "$B/runs/OLMo-2-0425-1B/LR9" \
        --probes "$B/probes/probes.jsonl" --procs "$SLURM_CPUS_PER_TASK" ;;
  smoke)
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
    "$PY" -m pytest -q tests/research/test_w8.py
    BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
    printf 'P 0 aligned 6\n' > "$RUN/smoke_runlist.txt"
    "$PY" -m wf.research.w8.lm_loop --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" \
        --b-runs "$B/runs/OLMo-2-0425-1B/LR9" --probes "$B/probes/probes.jsonl" --base "$BPATH" \
        --adapter-sha "$CODE/pace/research/W8_adapter_sha256.txt" \
        --n-check 24 --device cpu --dtype fp32 --bs 8 ;;
  gate)
    "$PY" -m wf.research.w8.gate --smoke "$RUN/smoke" --sim "$RUN/sim" --out "$RUN/gate.json" --n-episodes 6 ;;
  analysis)
    "$PY" -m wf.research.w8.analysis --sim "$RUN/sim" --offline "$RUN/offline" --lm "$RUN/lm" --out "$RUN/analysis" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
