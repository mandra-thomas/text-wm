#!/bin/bash
# Deviation W8LM-D1 (notes/research/W8LM_deviations.md): rerun the gate on run1's existing smoke and preparation
# outputs (written at 62a8381) with W8's tolerance for the scorer agreement, then the main run and the analysis.
#   bash code/pace/research/W8LM_resubmit_D1.sh        (from /storage/ice1/2/1/gmat3/research/W8LM, code at the new tag)
# Keeps the first gate and report (gate_62a8381.json, analysis_62a8381/) and records the SHA-256 of every smoke and
# preparation file before anything runs; the analysis job checks them again. Three queue slots; GPU worst case 0.75 h.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8LM
RUN_DIR=/storage/ice1/2/1/gmat3/research/W8LM/run1
SMOKE_COMMIT=62a8381d071a08a27b25e354789fd3b4fa908baa
test -d "$RUN_DIR/smoke" || { echo "no smoke outputs"; exit 1; }
test ! -e "$RUN_DIR/main/status.json" || { echo "main outputs exist: refused"; exit 1; }
test -e "$RUN_DIR/gate_62a8381.json" || cp -p "$RUN_DIR/gate.json" "$RUN_DIR/gate_62a8381.json"
test -e "$RUN_DIR/analysis_62a8381" || mv "$RUN_DIR/analysis" "$RUN_DIR/analysis_62a8381"
(cd "$RUN_DIR" && find smoke prep -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN_DIR/smoke_sha256_before_D1.txt"
export RUN_DIR SMOKE_COMMIT
MAIN_MIN=35
GATE=$(MODE=gate BUDGET_MIN=$MAIN_MIN sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:20:00 --nice=300 \
       --export=ALL -J W8LM-gate -o "logs/%x_%j.out" code/pace/research/W8LM_cpu.sbatch)
MAIN=$(MODE=main BUDGET_MIN=$MAIN_MIN sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 0:45:00 --nice=300 \
       --export=ALL -J W8LM-main -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterok:$GATE" \
       code/pace/research/W8LM_gpu.sbatch)
ANA=$(MODE=analysis sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:45:00 --nice=300 --export=ALL \
      -J W8LM-ana -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterany:$GATE:$MAIN" \
      code/pace/research/W8LM_cpu.sbatch)
echo "gate $GATE main $MAIN analysis $ANA"
