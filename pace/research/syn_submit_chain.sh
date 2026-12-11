#!/bin/bash
# Submit the synthetic study's chain once, from the ICE checkout at the freeze tag (notes/research/synthetic_tsys_design.md
# section 8). Six jobs: the pilot with its gate (GPU), four main jobs (GPU, one per model, afterok on the pilot job),
# the analysis (CPU, afterany on the four main jobs). Worst-case GPU time: 1.25 + 4 x 2.25 = 10.25 GPU-h (cap 13).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SYN
cd "${R}/code"
MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct
GPU="-A coc -q coc-ice -p ice-gpu"
P=$(SYN_MODE=pilot SYN_MODELS=${MODELS} sbatch --parsable --export=ALL ${GPU} -t 1:15:00 -J SYN-pilot pace/research/syn_gpu.sbatch)
echo "pilot+gate ${P}"
MAIN=()
for m in ${MODELS//:/ }; do
  j=$(SYN_MODE=main SYN_MODEL=${m} sbatch --parsable --export=ALL ${GPU} -t 2:15:00 -J "SYN-main-${m}" \
      --dependency=afterok:${P} pace/research/syn_gpu.sbatch)
  echo "main ${m} ${j}"
  MAIN+=("${j}")
done
DEP=$(IFS=:; echo "${MAIN[*]}")
A=$(SYN_MODELS=${MODELS} sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-cpu -t 1:00:00 -J SYN-analysis \
    --dependency=afterany:${DEP} pace/research/syn_cpu.sbatch)
echo "analysis ${A}"
