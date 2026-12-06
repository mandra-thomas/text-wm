#!/bin/bash
# Workstream C: submit the whole chain at once (notes/research/C_ladder_design.md section 6).
#   1. gate phase, every OLMo checkpoint and the Llama base (L40S)
#   2. gate phase, the Tulu rungs, after the Llama base (each exits without work unless the base passed a format)
#   3. aggregate the lineage gate files (CPU), after every gate job
#   4. full phase (L40S) and floor phase (A40) for every checkpoint, after the aggregate; each exits without work
#      unless its lineage gate file lists it
#   5. gate-phase metrics after step 3, ladder metrics after step 4 (CPU)
# Dependencies are afterany: a downstream job decides from the gate files, never from an upstream exit code.
set -euo pipefail
cd "$(dirname "$0")/.."
sub() { sbatch --parsable --account=coc --qos=coc-ice "$@"; }
C_ROOT=/storage/ice1/2/1/gmat3/research/C
mkdir -p logs
for f in "${C_ROOT}/inputs/items_C.jsonl" "${C_ROOT}/inputs/items_C.sha256"; do
  [[ -s "${f}" ]] || { echo "missing ${f}: build the items first (scripts/research/C_build_items.py)"; exit 1; }
done
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty tree: refused"; exit 1; }
# A lineage gate file from an earlier submission must never steer this chain: move it aside (kept, not deleted).
if [[ -d "${C_ROOT}/gates" ]]; then mv "${C_ROOT}/gates" "${C_ROOT}/gates_before_$(date +%Y%m%dT%H%M%S)"; fi
OLMO="olmo1b-base olmo1b-sft olmo1b-dpo olmo1b-rlvr1 olmo1b-instruct olmo7b-base olmo7b-sft olmo7b-dpo olmo7b-instruct"
TULU="tulu-sft tulu-dpo tulu-rl"
GATE_JOBS=()
for ck in ${OLMO} llama-base; do
  t=0:45:00; [[ ${ck} == olmo1b-* ]] && t=0:30:00
  j=$(sub --time=${t} --job-name=C-gate-${ck} --export=ALL,C_CKPT=${ck},C_PHASE=gate pace/C_score.sbatch)
  GATE_JOBS+=("${j}"); echo "gate ${ck} ${j}"
  [[ ${ck} == llama-base ]] && LLAMA_GATE=${j}
done
for ck in ${TULU}; do
  j=$(sub --time=0:45:00 --dependency=afterany:${LLAMA_GATE} --job-name=C-gate-${ck} \
        --export=ALL,C_CKPT=${ck},C_PHASE=gate pace/C_score.sbatch)
  GATE_JOBS+=("${j}"); echo "gate ${ck} ${j}"
done
DEP=$(IFS=:; echo "${GATE_JOBS[*]}")
AGG=$(sub --time=0:20:00 --dependency=afterany:${DEP} --job-name=C-aggregate --export=ALL,C_STEP=aggregate pace/C_cpu.sbatch)
echo "aggregate ${AGG}"
GA=$(sub --time=0:30:00 --dependency=afterany:${AGG} --job-name=C-gates-metrics --export=ALL,C_STEP=gates_analysis pace/C_cpu.sbatch)
echo "gates_analysis ${GA}"
FULL_JOBS=()
for ck in ${OLMO} llama-base ${TULU}; do
  tf=2:00:00; tl=1:30:00; [[ ${ck} == olmo1b-* ]] && { tf=1:00:00; tl=0:45:00; }
  j=$(sub --time=${tf} --dependency=afterany:${AGG} --job-name=C-full-${ck} --export=ALL,C_CKPT=${ck},C_PHASE=full pace/C_score.sbatch)
  FULL_JOBS+=("${j}"); echo "full ${ck} ${j}"
  j=$(sub --time=${tl} --constraint=gpu-a40 --dependency=afterany:${AGG} --job-name=C-floor-${ck} \
        --export=ALL,C_CKPT=${ck},C_PHASE=floor pace/C_score.sbatch)
  FULL_JOBS+=("${j}"); echo "floor ${ck} ${j}"
done
DEP=$(IFS=:; echo "${FULL_JOBS[*]}")
AN=$(sub --time=1:00:00 --dependency=afterany:${DEP} --job-name=C-analysis --export=ALL,C_STEP=analysis pace/C_cpu.sbatch)
echo "analysis ${AN}"
