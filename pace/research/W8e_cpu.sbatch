#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# W8e analysis by hand (implementation review I11), if the GPU job ended before it:
#   RUN_DIR=... [COMMIT=<the run's commit>] sbatch --export=ALL -A coc -q coc-ice -p ice-cpu -t 0:30:00 \
#       code/pace/research/W8e_cpu.sbatch
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8e
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
W8D=/storage/ice1/2/1/gmat3/research/W8d/run1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
cd "$CODE"
HEAD=${COMMIT:-$(git rev-parse HEAD)}     # COMMIT overrides: the commit the run's models were made at (confirming N9)
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep '^research-W8e-design-frozen-' >/dev/null || { echo "not at a W8e freeze tag"; exit 3; }
"$PY" -m wf.research.w8e.analysis --root "$RUN" --refs "$W8D/refs" --train-gate "$W8D/train_gate.json" --commit "$HEAD" \
    --out "$RUN/analysis"
