#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
# W8d CPU stages (notes/research/W8d_design.md, section 10). Pass variables before the command:
#   MODE=prepare  RUN_DIR=... sbatch --export=ALL ...   tests; the references for B2's episode sets (oracle, goal-free
#                                                       control, perfect learners, planted controls) at W8d's commit
#   MODE=analysis RUN_DIR=... sbatch --export=ALL ...   the analysis by hand (if the GPU job ended before it)
#   MODE=traingate RUN_DIR=... sbatch --export=ALL ...  the training gate by hand (after a training timeout or a
#                                                       deviation re-tag; review I7)
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8d
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
HEAD=$(git rev-parse HEAD)
echo "MODE=$MODE RUN=$RUN commit $HEAD host $(hostname) $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep '^research-W8d-design-frozen-' >/dev/null || { echo "not at a W8d freeze tag"; exit 3; }
mkdir -p "$RUN"
case "$MODE" in
  prepare)
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8d.py tests/research/test_w8c.py tests/research/test_w8.py
    "$PY" -m wf.research.w8c.sim refs --out "$RUN/refs" --platform b2 --procs "$SLURM_CPUS_PER_TASK" --commit "$HEAD" ;;
  traingate)
    "$PY" -m wf.research.w8d.train_gate --runs "$RUN/runs/OLMo-2-1124-7B/LR9" \
        --probes /storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl --out "$RUN/train_gate.json" \
        --manifest "$RUN/adapter_sha256.txt" --runlist-out "$RUN/runlist.txt" --commit "$HEAD" \
        --b7bt-runs /storage/ice1/2/1/gmat3/research/B7Bt/runs/OLMo-2-1124-7B/LR9 ;;
  analysis)
    "$PY" -m wf.research.w8d.analysis --root7 "$RUN" --root1 /storage/ice1/2/1/gmat3/research/W8c/run1 \
        --w8c-commit 5acfd273a5b05ebf794a5f0709fe58a406f571b9 --commit "$HEAD" \
        --probes /storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl \
        --b2-runs /storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9 --out "$RUN/analysis" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
