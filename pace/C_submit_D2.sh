#!/bin/bash
# Workstream C, deviation C-D2 chain (notes/research/C_ladder_design.md, section 13): competence judged on the full
# two-candidate score alone. The OLMo and Llama-base gates are recomputed on CPU from their stored neutral-task scores
# (no rescoring); gates/ and every gate run stay as they are; the new lineage files go to gates_D2/.
#   T    gate, Tulu SFT/DPO/RL (L40S, node-local weights; each exits unless the Llama base passes C-D2 in a format)
#   AGG  CPU: gates_D2/ lineage files + gate metrics, afterany T
#   F7, FLT  full phase, L40S: OLMo 7B; Llama base + Tulu          (afterany AGG; each checkpoint checks gates_D2/)
#   L7, LLT  floor phase, A40: same groups                          (afterany AGG)
#   AN   CPU: ladder metrics under C-D2, afterany F7 FLT L7 LLT
# OLMo 1B fails under C-D2 too (full-score AUC 0.64-0.66), so it gets no full or floor job.
set -euo pipefail
cd "$(dirname "$0")/.."
sub() { sbatch --parsable --account=coc --qos=coc-ice "$@"; }
C_ROOT=/storage/ice1/2/1/gmat3/research/C
mkdir -p logs
for f in "${C_ROOT}/inputs/items_C.jsonl" "${C_ROOT}/inputs/items_C.sha256"; do
  [[ -s "${f}" ]] || { echo "missing ${f}"; exit 1; }
done
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty tree: refused"; exit 1; }
if [[ -d "${C_ROOT}/gates_D2" ]]; then mv "${C_ROOT}/gates_D2" "${C_ROOT}/gates_D2_before_$(date +%Y%m%dT%H%M%S)"; fi
O7="olmo7b-base:olmo7b-sft:olmo7b-dpo:olmo7b-instruct"
TU="tulu-sft:tulu-dpo:tulu-rl"
LT="llama-base:${TU}"
R=C_GATE_RULE=D2
T=$(sub --time=1:30:00 --job-name=C-D2-gate-tulu --export=ALL,${R},C_CKPTS=${TU},C_PHASE=gate pace/C_multi.sbatch)
AGG=$(sub --time=0:45:00 --dependency=afterany:${T} --job-name=C-D2-aggregate \
        --export=ALL,C_STEP=aggregate_D2:gates_analysis_D2 pace/C_cpu.sbatch)
F7=$(sub --time=3:00:00 --dependency=afterany:${AGG} --job-name=C-D2-full-7b --export=ALL,${R},C_CKPTS=${O7},C_PHASE=full pace/C_multi.sbatch)
FLT=$(sub --time=3:30:00 --dependency=afterany:${AGG} --job-name=C-D2-full-llama --export=ALL,${R},C_CKPTS=${LT},C_PHASE=full pace/C_multi.sbatch)
L7=$(sub --time=2:30:00 --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-D2-floor-7b --export=ALL,${R},C_CKPTS=${O7},C_PHASE=floor pace/C_multi.sbatch)
LLT=$(sub --time=3:00:00 --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-D2-floor-llama --export=ALL,${R},C_CKPTS=${LT},C_PHASE=floor pace/C_multi.sbatch)
AN=$(sub --time=1:00:00 --dependency=afterany:${F7}:${FLT}:${L7}:${LLT} --job-name=C-D2-analysis \
       --export=ALL,C_STEP=analysis_D2 pace/C_cpu.sbatch)
echo "tulu_gate ${T} aggregate ${AGG} full_7b ${F7} full_llama ${FLT} floor_7b ${L7} floor_llama ${LLT} analysis ${AN}"
