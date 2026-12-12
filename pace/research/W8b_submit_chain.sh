#!/bin/bash
# Submit W8b from ICE at its frozen tag into a new run folder (three queue slots):
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8/run_w8b bash code/pace/research/W8b_submit_chain.sh
# prepare (tests, references, smoke, gate) -> GPU closed loop (afterok, and gate.json must pass) -> analysis (afterany).
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8
: "${RUN_DIR:?}"
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
PREP=$(MODE=prepare sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 1:30:00 --nice=600 --export=ALL -J W8b-prep \
       -o "logs/%x_%j.out" code/pace/research/W8b_cpu.sbatch)
LM=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 0:35:00 --nice=600 --export=ALL -J W8b-lm -o "logs/%x_%j.out" \
     --kill-on-invalid-dep=yes --dependency="afterok:$PREP" code/pace/research/W8b_gpu.sbatch)
ANA=$(MODE=analysis sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:20:00 --nice=600 --export=ALL -J W8b-ana \
      -o "logs/%x_%j.out" --dependency="afterany:$PREP:$LM" code/pace/research/W8b_cpu.sbatch)
echo "prepare $PREP gpu $LM analysis $ANA"
