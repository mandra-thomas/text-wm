#!/bin/bash
# Submits F2's whole chain (notes/research/F2_cuefree_design.md, section 11). Run on ICE from F2/code at the freeze tag.
# Worst case 0.33 + 2 x 1.33 = 3.0 GPU-h. A job whose dependency can no longer be met is removed, not left pending.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/F2/code
mkdir -p ../logs
# One chain only: a retry resubmits the failed stage onward by hand, and is logged.
[[ -z "$(squeue -h -u "${USER}" -o %j | grep '^F2-' || true)" ]] || { echo "F2 jobs are already queued: refused"; exit 2; }
for d in gates runs smoke analysis; do
  [[ -z "$(ls -A "../${d}" 2>/dev/null || true)" ]] || { echo "../${d} is not empty: refused"; exit 2; }
done
MAIN_MIN=80   # the main jobs' wall time in minutes; the smoke gate checks its cost projection against it
C="--account=coc --qos=coc-ice --nice=0 --kill-on-invalid-dep=yes --parsable --export=ALL --output=../logs/%x_%j.out --error=../logs/%x_%j.err"
CPU="${C} --partition=ice-cpu --time=1:00:00"
GPU="${C} --partition=ice-gpu"
cue=$(F2_MODE=cuegate sbatch ${CPU} --job-name=F2-cuegate pace/research/F2_cpu.sbatch)
smoke=$(F2_MODE=smoke F2_LIMIT=10 F2_MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct \
  sbatch ${GPU} --time=0:20:00 --job-name=F2-smoke --dependency=afterok:${cue} pace/research/F2_gpu.sbatch)
gate=$(F2_MODE=smokegate F2_LIMIT=10 F2_MAIN_MIN=${MAIN_MIN} sbatch ${CPU} --job-name=F2-smokegate --dependency=afterany:${smoke} pace/research/F2_cpu.sbatch)
mainA=$(F2_MODE=main F2_MODELS=qwen3-8b:llama3.1-8b sbatch ${GPU} --time=${MAIN_MIN} --job-name=F2-mainA --dependency=afterok:${gate} pace/research/F2_gpu.sbatch)
mainB=$(F2_MODE=main F2_MODELS=mistral-7b-v0.3:olmo2-7b-instruct sbatch ${GPU} --time=${MAIN_MIN} --job-name=F2-mainB --dependency=afterok:${gate} pace/research/F2_gpu.sbatch)
ana=$(F2_MODE=analyse sbatch ${CPU} --job-name=F2-analyse --dependency=afterany:${mainA}:${mainB} pace/research/F2_cpu.sbatch)
echo "cuegate=${cue} smoke=${smoke} smokegate=${gate} mainA=${mainA} mainB=${mainB} analyse=${ana}"
