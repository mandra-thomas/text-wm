#!/bin/bash
# Submit W8c from ICE at its frozen tag into a new run folder (three queue slots):
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8c/run1 bash code/pace/research/W8c_submit_chain.sh
# prepare (CPU: tests, B2 references, OLMo smoke, gate) -> GPU closed loops (afterok, and gate.json must pass)
#                                                       -> symbolic platform (CPU, afterok, on DR's node type
#                                                          AMD EPYC 7513, feature cpu-amd): DR retraining and loops
# Both the GPU job and the symbolic job end with the analysis; whichever finishes last reports every part.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8c
: "${RUN_DIR:?}"
# RESUME=1 reuses a run folder whose earlier chain stopped before any closed loop (deviation W8c-D1); finished units are
# kept and skipped
[[ "${RESUME:-0}" == 1 ]] || test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
PREP=$(MODE=prepare sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:45:00 --nice=300 --export=ALL -J W8c-prep \
       -o "logs/%x_%j.out" code/pace/research/W8c_cpu.sbatch)
LM=$(STOP_MIN=265 sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 5:00:00 --nice=300 --export=ALL -J W8c-lm \
     -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$PREP" --deadline=2026-12-16T17:00:00 \
     code/pace/research/W8c_gpu.sbatch)
SYM=$(MODE=sym sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 10:00:00 --nice=300 --export=ALL -J W8c-sym \
      -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$PREP" --deadline=2026-12-16T22:00:00 \
      --constraint=cpu-amd code/pace/research/W8c_cpu.sbatch)
echo "prepare $PREP gpu $LM sym $SYM"
