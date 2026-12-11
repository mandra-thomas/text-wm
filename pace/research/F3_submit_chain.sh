#!/bin/bash
# Submit F3's chain from the ICE checkout at the freeze tag (notes/research/F3_belief_design.md section 8):
#   smoke (GPU, all three arms, 8 pairs per item set) -> gate (CPU, afterany) -> three main jobs (GPU, one per arm,
#   afterok on the gate job; each reads gate.json itself) -> analysis (CPU, afterany on the three mains).
# Worst case GPU: 15 min (smoke) + 3 x 65 min = 3.50 GPU-h, inside the 4 GPU-h cap. Reserve it in the ledger FIRST.
set -euo pipefail
unset F3_LIMIT F3_GATE F3_MODE F3_ARMS  # --export=ALL would pass leftovers to every job
cd /storage/ice1/2/1/gmat3/research/F3/code
mkdir -p logs
G="-A coc -q coc-ice --nice=0"
S=$(F3_ARMS=qwen_block:qwen_plain:olmo F3_LIMIT=8 sbatch --parsable --export=ALL $G -p ice-gpu -t 0:15:00 \
      -J F3-smoke pace/research/F3_gpu.sbatch)
K=$(F3_MODE=gate F3_ARMS=qwen_block:qwen_plain:olmo sbatch --parsable --export=ALL $G -p ice-cpu \
      -t 0:15:00 -J F3-gate --dependency=afterany:${S} pace/research/F3_cpu.sbatch)
M=()
for arm in qwen_block qwen_plain olmo; do
  M+=($(F3_ARMS=${arm} F3_GATE=/storage/ice1/2/1/gmat3/research/F3/gates/gate.json sbatch --parsable --export=ALL $G \
        -p ice-gpu -t 1:05:00 -J F3-main-${arm} --dependency=afterok:${K} --kill-on-invalid-dep=yes pace/research/F3_gpu.sbatch))
done
A=$(F3_MODE=analyse F3_ARMS=qwen_block:qwen_plain:olmo sbatch --parsable --export=ALL $G -p ice-cpu -t 0:45:00 \
      -J F3-analysis --dependency=afterany:${M[0]}:${M[1]}:${M[2]} pace/research/F3_cpu.sbatch)
echo "smoke ${S} gate ${K} mains ${M[*]} analysis ${A}"
