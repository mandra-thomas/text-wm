#!/bin/bash
#SBATCH --job-name=W8-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# W8 CPU stages. MODE is one of sim, offline, smoke, gate, analysis (see W8_submit_chain.sh). Variables are passed as
#   MODE=sim RUN_DIR=... sbatch --export=ALL ... (never --export=ALL,VAR=...: Slurm cuts values at commas).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
BR=/storage/ice1/2/1/gmat3/research/B
BRUNS=$BR/runs/OLMo-2-0425-1B/LR9
PROBES=$BR/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true
cd "$CODE"
echo "MODE=$MODE RUN=$RUN commit $(git rev-parse HEAD) host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
mkdir -p "$RUN"
RUNLIST=$CODE/pace/research/W8_runlist.txt
SHA=$CODE/pace/research/W8_adapter_sha256.txt
case "$MODE" in
  sim)
    "$PY" -m wf.research.w8.sim --out "$RUN/sim" --n-curve 10000 --n-ref 1500 --procs "$SLURM_CPUS_PER_TASK" ;;
  offline)
    "$PY" -m wf.research.w8.offline --out "$RUN/offline" --b-runs "$BRUNS" --probes "$PROBES" --n 1500 \
        --procs "$SLURM_CPUS_PER_TASK" ;;
  smoke)
    rm -rf "$RUN/smoke"
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8.py
    BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
    printf 'P 0 aligned 3\nPR 0 aligned 1\nP 0 neutral 1\n' > "$RUN/smoke_runlist.txt"
    "$PY" -m wf.research.w8.lm_loop --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" --b-runs "$BRUNS" \
        --probes "$PROBES" --base "$BPATH" --adapter-sha "$SHA" --n-check 24 --device cpu --dtype fp32 --bs 8 ;;
  gate)
    "$PY" -m wf.research.w8.gate --smoke "$RUN/smoke" --sim "$RUN/sim" --out "$RUN/gate.json" --runlist "$RUNLIST" \
        --adapter-sha "$SHA" --b-runs "$BRUNS" ;;
  analysis)
    "$PY" -m wf.research.w8.analysis --sim "$RUN/sim" --offline "$RUN/offline" --lm "$RUN/lm" --runlist "$RUNLIST" \
        --out "$RUN/analysis" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
