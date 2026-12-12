#!/bin/bash
#SBATCH --job-name=W8b-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# W8b CPU stages. MODE=prepare: tests, fresh reference sets, CPU smoke, then W8's gate (one job, to use few queue slots).
# MODE=analysis: report. Pass variables as MODE=... RUN_DIR=... sbatch --export=ALL ...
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
echo "MODE=$MODE RUN=$RUN commit $(git rev-parse HEAD) host $(hostname) $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
mkdir -p "$RUN"
RUNLIST=$CODE/pace/research/W8b_runlist.txt
SHA=$CODE/pace/research/W8_adapter_sha256.txt
case "$MODE" in
  prepare)
    rm -f "$RUN/gate.json"; rm -rf "$RUN/smoke"
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8b.py tests/research/test_w8.py
    "$PY" -m wf.research.w8b.prep --out "$RUN/prep" --n 1000
    BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
    printf 'P 0 aligned 40\nPR 0 aligned 1\nP 0 neutral 1\n' > "$RUN/smoke_runlist.txt"
    OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK "$PY" -m wf.research.w8b.loop --prep "$RUN/prep" --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" \
        --b-runs "$BRUNS" --probes "$PROBES" --base "$BPATH" --adapter-sha "$SHA" --n-check 24 --device cpu --dtype fp32 --bs 8
    # the divergence pass must have finished without error and re-queried at least one episode (design section 5)
    test ! -e "$RUN/smoke/P/seed0/aligned/DIVERGENCE_ERROR.json" || { echo "divergence pass failed in the smoke"; exit 4; }
    "$PY" -c "import json,sys; d=json.load(open('$RUN/smoke/P/seed0/aligned/DIVERGENCE_DONE')); sys.exit(0 if d['n'] >= 1 else 1)"       || { echo "divergence pass re-queried no episode in the smoke"; exit 4; }
    "$PY" -m wf.research.w8.gate --smoke "$RUN/smoke" --sim "$RUN/prep" --out "$RUN/gate.json" --runlist "$RUNLIST" \
        --adapter-sha "$SHA" --b-runs "$BRUNS" ;;
  analysis)
    "$PY" -m wf.research.w8b.analysis --prep "$RUN/prep" --lm "$RUN/lm" --runlist "$RUNLIST" --out "$RUN/analysis" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
