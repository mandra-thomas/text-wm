#!/bin/bash
# Submit W8LM's chain from ICE, at the frozen commit, into a new run folder:
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8LM/run1 bash code/pace/research/W8LM_submit_chain.sh
# 1. smoke and gate (one GPU, 1 h; the smoke stops starting models after 45 min, so the gate always runs): CPU preparation, the smoke of all four models, gate.json;
# 2. main (one GPU, 3 h; after 1 succeeds as a job, and it checks gate.json itself);
# 3. analysis (CPU; after both, whatever happened).
# Three queue slots. GPU worst case 1.0 + 3.0 = 4.0 GPU-h, reserved in the shared ledger before submission.
# One infrastructure retry at most (design section 11): main with -t 1:00:00 and BUDGET_MIN=50, or smoke with -t 1:00:00
# (SMOKE_MIN=45), into the same RUN_DIR; worst case then 5.0 GPU-h.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8LM
: "${RUN_DIR:?}"
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
MAIN_MIN=170          # the main job's scoring budget, inside its 3 h limit; the gate sizes against it
SMK=$(MODE=smoke BUDGET_MIN=$MAIN_MIN SMOKE_MIN=45 sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 1:00:00 --nice=300 \
      --export=ALL -J W8LM-smoke -o "logs/%x_%j.out" code/pace/research/W8LM_gpu.sbatch)
MAIN=$(MODE=main BUDGET_MIN=$MAIN_MIN sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 3:00:00 --nice=300 \
       --export=ALL -J W8LM-main -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$SMK" \
       code/pace/research/W8LM_gpu.sbatch)
ANA=$(MODE=analysis sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:45:00 --nice=300 --export=ALL \
      -J W8LM-ana -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterany:$SMK:$MAIN" \
      code/pace/research/W8LM_cpu.sbatch)
echo "smoke $SMK main $MAIN analysis $ANA"
