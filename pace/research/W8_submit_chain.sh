#!/bin/bash
# Submit W8's chain from ICE, at the frozen commit, into a new run folder:
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8/run1 bash pace/research/W8_submit_chain.sh
# simulation and stored-score analysis (no dependency); smoke; gate (after smoke and simulation, whatever they returned: it
# fails closed); GPU closed loop (after the gate succeeds as a job; it checks gate.json itself); analysis (after everything).
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8
: "${RUN_DIR:?}"
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
cpu() {  # name, mode, minutes, dependency
  MODE=$2 sbatch --parsable -A coc -q coc-ice -p ice-cpu -t "$3" --nice=600 --export=ALL -J "W8-$1" \
    -o "logs/%x_%j.out" --kill-on-invalid-dep=yes ${4:+--dependency=$4} code/pace/research/W8_cpu.sbatch
}
SIM=$(cpu sim sim 2:00:00)
OFF=$(cpu off offline 1:00:00)
SMK=$(cpu smoke smoke 2:00:00)
GATE=$(cpu gate gate 0:20:00 "afterany:$SIM:$SMK")
LM=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 0:50:00 --nice=600 --export=ALL -J W8-lm -o "logs/%x_%j.out" \
     --kill-on-invalid-dep=yes --dependency="afterok:$GATE" code/pace/research/W8_gpu.sbatch)
ANA=$(cpu ana analysis 0:30:00 "afterany:$SIM:$OFF:$GATE:$LM")
echo "sim $SIM offline $OFF smoke $SMK gate $GATE gpu $LM analysis $ANA"
