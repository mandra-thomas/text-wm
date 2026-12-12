#!/bin/bash
# Submit W8LMb from ICE, with code_b a clean checkout at the W8LMb freeze tag:
#   bash code_b/pace/research/W8LMb_submit.sh           (from /storage/ice1/2/1/gmat3/research/W8LM)
# 1. GPU (one L40S, 30 min): preparation, smoke of Qwen3-8B rules-free, gate, main (only if gate.json passes);
# 2. analysis (CPU, after 1 whatever happened). Two queue slots; GPU worst case 0.5 GPU-h, reserved before submission.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8LM
TAG=research-W8LMb-design-frozen-2026-12-12
test "$(git -C code_b describe --exact-match --tags HEAD 2>/dev/null)" = "$TAG" || { echo "code_b is not at $TAG"; exit 1; }
RUN_DIR=/storage/ice1/2/1/gmat3/research/W8LM/run_b
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
test -f run1/gate.json || { echo "the reference run (W8LM run1) is missing"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
GPU=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 0:30:00 --nice=300 --export=ALL -J W8LMb-gpu \
      -o "logs/%x_%j.out" code_b/pace/research/W8LMb_gpu.sbatch)
ANA=$(MODE=analysis sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:30:00 --nice=300 --export=ALL -J W8LMb-ana \
      -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterany:$GPU" code_b/pace/research/W8LMb_cpu.sbatch)
echo "gpu $GPU analysis $ANA"
