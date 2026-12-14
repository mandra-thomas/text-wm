#!/usr/bin/env bash
# W9 v2 submission from the ICE login node in the frozen checkout, by the coordinator after owner approval
# (modelled on research/W2s2:pace/W2s2_submit.sh). Every job carries --deadline 2026-12-16T21:00:00 (cluster time, EST)
# and --nice (W9V2_NICE, default 2000). The job environment is rebuilt explicitly.
#   pace/research/W9v2_submit.sh smoke-lora        GPU, 0:30: contrast-blind timing smoke of the OLMo-1B LoRA loop
#   pace/research/W9v2_submit.sh smoke-tiny        CPU, 0:30: the same for W6's tiny model (no GPU)
#   pace/research/W9v2_submit.sh main-tiny         CPU job array, one task per line of main_tiny.jsonl (no GPU)
#   pace/research/W9v2_submit.sh main-lora PLAN    GPU job array, one task per plan line (PLAN: main_lora_minimal or
#                                                  main_lora_full; at most W9V2_GPU_CONC tasks at once, default 4),
#                                                  then CPU analysis after the whole array (afterany)
#   pace/research/W9v2_submit.sh analyse-tiny|analyse-lora
#   pace/research/W9v2_submit.sh main-tiny-packed  deviation D1: main_tiny.jsonl packed into 4 CPU jobs (24 cores, 12
#                                                  runs each, 12 at a time), for the per-user submitted-job limit
#   pace/research/W9v2_submit.sh followup-f1       post hoc follow-up F1 (design note 13): ONE CPU job, 24 cores,
#                                                  limit 3:00, runs then analysis in the same job (no GPU)
# Deviation D1 (2026-12-15): the helper runs from an immutable per-tag execution directory
# /storage/ice1/2/1/gmat3/research/W9v2/exec/<tag>/ and takes the code directory from its own location; jobs already
# queued from ${ROOT}/code keep using that checkout, which is never re-checked-out.
# Reserve GPU hours in the ledger first (design note, section 8): smoke-lora at most 0.5; main-lora as stated there.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W9v2
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${CODE}"
git describe --exact-match --tags HEAD | grep -qE '^research-W9v2-' || { echo "not at a research-W9v2-* tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
NICE="${W9V2_NICE:-2000}"
mkdir -p "${ROOT}/logs" "${ROOT}/gates"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00)
GPU=(-p ice-gpu --gres=gpu:1 --constraint="gpu-h100|gpu-h200" --cpus-per-task=6 --mem=64G)
CPU=(-p ice-cpu --cpus-per-task=4 --mem=16G)
sub() {  # sub LIMIT_S STAGE BACKEND PLAN sbatch-args... ; prints the job id; logs a successful submission
  local lim="$1" stage="$2" b="$3" plan="$4"; shift 4
  local id
  id=$(env -u W9V2_DEV W9V2_ROOT="${ROOT}" W9V2_CODE="${CODE}" W9V2_LIMIT_S="${lim}" W9V2_STAGE="${stage}" \
       W9V2_BACKEND="${b}" W9V2_PLAN="${plan}" W9V2_PACK_INDEX="${W9V2_PACK_INDEX:-}" W9V2_PACK_COUNT="${W9V2_PACK_COUNT:-}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@" \
       pace/research/W9v2_neural.sbatch) || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) ${stage} ${b} ${plan} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
already() { [[ -f "${ROOT}/jobs.txt" ]] && grep -qE " $1 $2 ${3:-[^ ]*} [0-9]+ sbatch" "${ROOT}/jobs.txt"; }
case "${1:?}" in
  smoke-lora) already smoke lora && { echo "already submitted"; exit 1; }
              sub 1800 smoke lora none "${GPU[@]}" -t 0:30:00 -J W9v2-smoke-lora ;;
  smoke-tiny) already smoke tiny && { echo "already submitted"; exit 1; }
              sub 1800 smoke tiny none "${CPU[@]}" -t 0:30:00 -J W9v2-smoke-tiny ;;
  main-tiny)  P=pace/research/W9v2_plans/main_tiny.jsonl
              already main tiny "${P}" && { echo "already submitted"; exit 1; }
              n=$(grep -c '^{' "${P}")
              sub 14400 main tiny "${P}" "${CPU[@]}" -t 4:00:00 -J W9v2-main-tiny --array=0-$((n - 1))%24 ;;
  main-lora)  case "${2:?main_lora_minimal or main_lora_full}" in main_lora_minimal|main_lora_full) ;; *) echo "bad plan"; exit 1 ;; esac
              P=pace/research/W9v2_plans/${2}.jsonl
              already main lora "${P}" && { echo "already submitted"; exit 1; }
              n=$(grep -c '^{' "${P}")
              T="${W9V2_LORA_TIME:-1:30:00}"
              lim=$(echo "${T}" | awk -F: '{print $1*3600+$2*60+$3}')
              a=$(sub "${lim}" main lora "${P}" "${GPU[@]}" -t "${T}" -J W9v2-main-lora --array=0-$((n - 1))%"${W9V2_GPU_CONC:-4}") \
                || { echo "submission failed"; exit 1; }
              z=$(sub 3600 analyse lora none "${CPU[@]}" -t 1:00:00 -J W9v2-analyse-lora --dependency=afterany:"${a}") \
                || { scancel "${a}"; echo "analysis submission failed; ${a} cancelled"; exit 1; }
              echo "${a} ${z}" ;;
  main-tiny-packed)
              P=pace/research/W9v2_plans/main_tiny.jsonl
              already pack tiny "${P}" && { echo "already submitted"; exit 1; }
              ids=()
              for i in 0 1 2 3; do
                id=$(W9V2_PACK_INDEX=$i W9V2_PACK_COUNT=4 sub 21600 pack tiny "${P}" -p ice-cpu --cpus-per-task=24 --mem=96G \
                     -t 6:00:00 -J "W9v2-tiny-pack$i") || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "submission $i failed; earlier packs cancelled"; exit 1; }
                ids+=("${id}")
              done
              echo "${ids[*]}   (run analyse-tiny after all four have ended)" ;;
  followup-f1)
              already followup cpu none && { echo "already submitted"; exit 1; }
              id=$(env -u W9V2_DEV W9V2_ROOT="${ROOT}" W9V2_CODE="${CODE}" W9V2_LIMIT_S=10800 \
                   sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-cpu --cpus-per-task=24 --mem=64G -t 3:00:00 \
                   pace/research/W9v2_followup.sbatch) || { echo "submission failed"; exit 1; }
              id="${id%%;*}"
              echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) followup cpu none ${id} sbatch ${COMMON[*]} followup-f1" >> "${ROOT}/jobs.txt"
              echo "${id}" ;;
  analyse-tiny) sub 3600 analyse tiny none "${CPU[@]}" -t 1:00:00 -J W9v2-analyse-tiny ;;
  analyse-lora) sub 3600 analyse lora none "${CPU[@]}" -t 1:00:00 -J W9v2-analyse-lora ;;
  *) echo "unknown command"; exit 1 ;;
esac
