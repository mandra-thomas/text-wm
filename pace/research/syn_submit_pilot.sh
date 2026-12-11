#!/bin/bash
# Submit the synthetic study's competence pilot with its gate: ONE GPU job (four models, then wf.research.syn.gate).
# Reserve 0.75 GPU-h in the shared ledger first (one GPU x -t 0:45). The main run is not chained (design section 8).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SYN
cd "${R}/code"
mkdir -p "${R}/logs" "${R}/gates"
MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct
P=$(SYN_MODE=pilot SYN_MODELS=${MODELS} sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-gpu -t 0:45:00 \
    -J SYN-pilot pace/research/syn_gpu.sbatch)
echo "pilot+gate ${P}"
