#!/bin/bash
# Submit W8LMb from ICE, with code_b a clean checkout at the W8LMb freeze tag:
#   bash code_b/pace/research/W8LMb_submit.sh           (from /storage/ice1/2/1/gmat3/research/W8LM)
# 1. GPU (one L40S, 30 min): preparation, smoke of Qwen3-8B rules-free, gate, main (only if gate.json passes);
# 2. analysis (CPU, after 1 whatever happened). Two queue slots; GPU worst case 0.5 GPU-h, reserved before submission.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8LM
TAG=research-W8LMb-design-frozen-2026-12-12
R1=research-W8LM-design-frozen-2026-12-12-r1
git -C code_b tag --points-at HEAD | grep -qx "$TAG" || { echo "code_b is not at $TAG"; exit 1; }
test -z "$(git -C code_b status --porcelain)" || { echo "code_b is not clean"; exit 1; }
git -C code_b merge-base --is-ancestor "$R1" HEAD || { echo "$R1 is not an ancestor of HEAD"; exit 1; }
git -C code_b diff --quiet "$R1" HEAD -- wf/ ':!wf/research/w8lmb' || { echo "W8LM's code changed since $R1"; exit 1; }
RUN_DIR=/storage/ice1/2/1/gmat3/research/W8LM/run_b
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
test -f run1/gate.json || { echo "the reference run (W8LM run1) is missing"; exit 1; }
mkdir -p logs "$RUN_DIR"
export RUN_DIR
GPU=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 0:30:00 --nice=300 --export=ALL -J W8LMb-gpu \
      -o "logs/%x_%j.out" code_b/pace/research/W8LMb_gpu.sbatch)
ANA=$(MODE=analysis sbatch --parsable -A coc -q coc-ice -p ice-cpu -t 0:45:00 --nice=300 --export=ALL -J W8LMb-ana \
      -o "logs/%x_%j.out" --kill-on-invalid-dep=yes --dependency="afterany:$GPU" code_b/pace/research/W8LMb_cpu.sbatch)
echo "gpu $GPU analysis $ANA"
