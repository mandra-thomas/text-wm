#!/bin/bash
# Submit W8d from ICE at its freeze tag into a new run folder (three queue slots), ONLY after the coordinator relays the
# owner's approval and the ledger reservation (4.92 GPU-hours) is recorded:
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8d/run1 bash code/pace/research/W8d_submit_chain.sh
# prepare (CPU: tests, references)  \
#                                     -> planner (GPU, afterok both; train_gate.json and gate.json must pass)
# train (one H200: 12 7B runs, gate) /
# code/ is a clean clone at the W8d freeze tag, code_b7/ a clean clone at research-B7Bt-main-frozen-2026-12-12.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8d
: "${RUN_DIR:?}"
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
PREP=$(MODE=prepare sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 1:00:00 --nice=300 --export=ALL -J W8d-prep \
       -o "logs/%x_%j.out" code/pace/research/W8d_cpu.sbatch)
TRAIN=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 2:10:00 --nice=300 --export=ALL -J W8d-train \
        -o "logs/%x_%j.out" --deadline=2026-12-16T14:00:00 code/pace/research/W8d_train.sbatch)
LM=$(STOP_MIN=150 sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 2:45:00 --nice=300 --export=ALL -J W8d-lm \
     -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$PREP:$TRAIN" --deadline=2026-12-16T17:00:00 \
     code/pace/research/W8d_gpu.sbatch)
echo "prepare $PREP train $TRAIN planner $LM"
