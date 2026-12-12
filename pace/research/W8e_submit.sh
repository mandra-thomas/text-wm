#!/bin/bash
# Submit W8e from ICE at its freeze tag (one queue slot), after W8d's prepare and training jobs:
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8e/run1 W8D_PREP=<id> W8D_TRAIN=<id> bash code/pace/research/W8e_submit.sh
# The job starts only after both succeed (afterok), and ends by Dec 16 17:00 (--deadline). 3 GPU-hours reserved.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8e
: "${RUN_DIR:?}" "${W8D_PREP:?}" "${W8D_TRAIN:?}"
[[ "${RESUME:-0}" == 1 ]] || test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
( cd code && test -z "$(git status --porcelain)" && git tag --points-at HEAD | grep '^research-W8e-design-frozen-' >/dev/null ) \
  || { echo "code/ is dirty or not at a W8e freeze tag"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
J=$(STOP_MIN=160 sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 3:00:00 --nice=300 --export=ALL -J W8e-gpu \
    -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$W8D_PREP:$W8D_TRAIN" \
    --deadline=2026-12-16T17:00:00 code/pace/research/W8e_gpu.sbatch)
echo "W8e $J (afterok $W8D_PREP:$W8D_TRAIN)"
