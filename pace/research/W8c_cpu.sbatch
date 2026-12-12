#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
# W8c CPU stages (notes/research/W8c_design.md, section 8). Pass variables before the command:
#   MODE=prepare RUN_DIR=... sbatch --export=ALL ...   tests, B2 references, OLMo CPU smoke (adapter swap), gate.json
#   MODE=sym     RUN_DIR=... sbatch --export=ALL ...   DR retraining, DR references, the symbolic-platform closed
#                                                      loops, the analysis; then W6 references, the design
#                                                      simulation and the analysis again
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8c
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
B2RUNS=/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9
B2PROBES=/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl
DRRUNS=/storage/ice1/2/1/gmat3/research/DR/w6/runs/n20000_s2000_lr0.001_w6pre
DRPROBES=/storage/ice1/2/1/gmat3/research/DR/probes/probes.jsonl
W6RUNS=/storage/ice1/2/1/gmat3/research/W6/out/runs/ft/sym/ref/n20000/LR9
BPROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
HEAD=$(git rev-parse HEAD)
echo "MODE=$MODE RUN=$RUN commit $HEAD host $(hostname) $(lscpu | grep 'Model name' | head -1) $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-W8c-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a W8c freeze tag: no work done"; exit 3; }
mkdir -p "$RUN"
RUNLIST=$CODE/pace/research/W8c_runlist.txt
SHA=$CODE/pace/research/W8c_adapter_sha256.txt
case "$MODE" in
  prepare)
    rm -f "$RUN/gate.json"; rm -rf "$RUN/smoke"
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8c.py tests/research/test_w8.py
    # failures below are left to the gate, which the GPU job reads; they do not cancel the symbolic job (review I6)
    "$PY" -m wf.research.w8c.sim refs --out "$RUN/refs" --platform b2 --procs "$SLURM_CPUS_PER_TASK" --commit "$HEAD" \
        || echo "B2 references failed"
    BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
    printf 'P 3 w8\nP 3 voi\nPR 3 w8\nPR 3 voi\n' > "$RUN/smoke_runlist.txt"
    OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK "$PY" -m wf.research.w8c.lm --out "$RUN/smoke" --runlist "$RUN/smoke_runlist.txt" \
        --b2-runs "$B2RUNS" --probes "$B2PROBES" --base "$BPATH" --adapter-sha "$SHA" --n-check 24 --n-voi 4 --n-w8 10 \
        --device cpu --dtype fp32 --bs 16 --commit "$HEAD" || echo "smoke failed"
    "$PY" -m wf.research.w8c.gate --smoke "$RUN/smoke" --refs "$RUN/refs" --out "$RUN/gate.json" --runlist "$RUNLIST" \
        --adapter-sha "$SHA" --b2-runs "$B2RUNS" --commit "$HEAD" || echo "gate crashed: no gate.json, so no GPU work" ;;
  sym)
    W=$SLURM_CPUS_PER_TASK
    ANA=( "$PY" -m wf.research.w8c.analysis --root "$RUN" --out "$RUN/analysis" --dr-probes "$DRPROBES" --commit "$HEAD" )
    # 1. DR's 150 runs trained again with save_model true (DR's configuration otherwise), compared with DR's scores.
    #    Reproduction is exact only on DR's node type (AMD EPYC 7513); the submit script pins it, and every run's
    #    reproduction is recorded and counted in the report.
    "$PY" -m wf.research.w8c.sym retrain --out "$RUN/drmodels" --dr-runs "$DRRUNS" --probes "$DRPROBES" --workers "$W" \
        --commit "$HEAD" || echo "some retraining failed (listed above)"
    # 2. the primary symbolic references (DR), then the loops: DR's retrained models first, then W6's models
    "$PY" -m wf.research.w8c.sim refs --out "$RUN/refs" --platform dr --procs "$W" --commit "$HEAD" || echo "DR references failed"
    M=$RUN/sym_models.txt; : > "$M"
    for s in $(seq 0 29); do for a in rm1 rmh r0 rph rp1; do d=$RUN/drmodels/dr/$a/seed$s
      [[ -f $d/DONE ]] && echo "dr $a $s $d/model_final.pt $d/scores_final.jsonl.gz $DRPROBES" >> "$M"; done; done
    for s in $(seq 0 59); do for a in P PR; do d=$W6RUNS/$a/seed$s
      [[ -f $d/model_final.pt ]] && echo "w6 $a $s $d/model_final.pt $d/scores_final.jsonl.gz $BPROBES" >> "$M"; done; done
    wc -l "$M"
    "$PY" -m wf.research.w8c.sym loop --models "$M" --out "$RUN/sym" --n-voi 1000 --n-w8 1000 --workers "$W" \
        --commit "$HEAD" || echo "some loops failed (listed above)"
    "${ANA[@]}" || echo "analysis failed"
    # 3. exploratory references (W6) and the design simulation at the frozen commit, then the analysis again
    "$PY" -m wf.research.w8c.sim refs --out "$RUN/refs" --platform w6 --procs "$W" --commit "$HEAD" || echo "W6 references failed"
    "$PY" -m wf.research.w8c.sim design --out "$RUN/design" --n 2000 --procs "$W" --commit "$HEAD" || echo "design simulation failed"
    "${ANA[@]}" ;;
  analysis)
    "$PY" -m wf.research.w8c.analysis --root "$RUN" --out "$RUN/analysis" --dr-probes "$DRPROBES" --commit "$HEAD" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
