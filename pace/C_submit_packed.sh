#!/bin/bash
# Workstream C, packed chain (deviation C-D1): the same steps, gates and afterany dependencies as pace/C_submit.sh,
# in 10 jobs instead of 42 (the cluster caps submitted jobs per user; this workstream's share is 12).
#   gate:  G1 = OLMo 1B x5, Llama base, Tulu x3 (the Tulu rungs exit without work unless the base passed a format)
#          G2 = OLMo 7B x4
#   CPU:   aggregate + gate-phase metrics, after G1 and G2
#   full (L40S) and floor (A40), after the aggregate: OLMo 1B, OLMo 7B, Llama/Tulu (each checkpoint checks its
#          lineage gate file and does nothing unless listed)
#   CPU:   ladder metrics after every full and floor job
set -euo pipefail
cd "$(dirname "$0")/.."
sub() { sbatch --parsable --account=coc --qos=coc-ice "$@"; }
C_ROOT=/storage/ice1/2/1/gmat3/research/C
mkdir -p logs
for f in "${C_ROOT}/inputs/items_C.jsonl" "${C_ROOT}/inputs/items_C.sha256"; do
  [[ -s "${f}" ]] || { echo "missing ${f}"; exit 1; }
done
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty tree: refused"; exit 1; }
if [[ -d "${C_ROOT}/gates" ]]; then mv "${C_ROOT}/gates" "${C_ROOT}/gates_before_$(date +%Y%m%dT%H%M%S)"; fi
O1="olmo1b-base:olmo1b-sft:olmo1b-dpo:olmo1b-rlvr1:olmo1b-instruct"
O7="olmo7b-base:olmo7b-sft:olmo7b-dpo:olmo7b-instruct"
LT="llama-base:tulu-sft:tulu-dpo:tulu-rl"
G1=$(sub --time=2:30:00 --job-name=C-gate-1b-llama --export=ALL,C_CKPTS=${O1}:${LT},C_PHASE=gate pace/C_multi.sbatch)
G2=$(sub --time=2:00:00 --job-name=C-gate-7b --export=ALL,C_CKPTS=${O7},C_PHASE=gate pace/C_multi.sbatch)
echo "gate ${G1} ${G2}"
AGG=$(sub --time=0:45:00 --dependency=afterany:${G1}:${G2} --job-name=C-aggregate \
        --export=ALL,C_STEP=aggregate:gates_analysis pace/C_cpu.sbatch)
echo "aggregate+gates_metrics ${AGG}"
F1=$(sub --time=3:00:00 --dependency=afterany:${AGG} --job-name=C-full-1b --export=ALL,C_CKPTS=${O1},C_PHASE=full pace/C_multi.sbatch)
F2=$(sub --time=4:00:00 --dependency=afterany:${AGG} --job-name=C-full-7b --export=ALL,C_CKPTS=${O7},C_PHASE=full pace/C_multi.sbatch)
F3=$(sub --time=4:00:00 --dependency=afterany:${AGG} --job-name=C-full-llama --export=ALL,C_CKPTS=${LT},C_PHASE=full pace/C_multi.sbatch)
L1=$(sub --time=2:00:00 --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-floor-1b --export=ALL,C_CKPTS=${O1},C_PHASE=floor pace/C_multi.sbatch)
L2=$(sub --time=3:00:00 --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-floor-7b --export=ALL,C_CKPTS=${O7},C_PHASE=floor pace/C_multi.sbatch)
L3=$(sub --time=3:00:00 --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-floor-llama --export=ALL,C_CKPTS=${LT},C_PHASE=floor pace/C_multi.sbatch)
echo "full ${F1} ${F2} ${F3} floor ${L1} ${L2} ${L3}"
AN=$(sub --time=1:00:00 --dependency=afterany:${F1}:${F2}:${F3}:${L1}:${L2}:${L3} --job-name=C-analysis \
       --export=ALL,C_STEP=analysis pace/C_cpu.sbatch)
echo "analysis ${AN}"
