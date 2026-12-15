#!/usr/bin/env bash
# CL2 submission from the ICE login node, from the immutable exec dir of a tag (CL2_make_exec.sh). Adapted from
# CL_submit.sh. Run by the session lead only.
#   <exec>/pace/research/CL2_submit.sh smoke          one 48 GB job: Llama-3.1-8B, Qwen3-8B, Qwen3.5-9B (limit 0:40)
#   <exec>/pace/research/CL2_submit.sh main TIER JOB LIMIT      one job per model: A Qwen3-8B, B Llama-3.1-8B, C Qwen3.5-9B,
#                                                     D Qwen3.8-27B (smoke, gate and evaluation, card of 80 GB or more);
#                                                     LIMIT h:mm:ss. A second submission asks for the first one's card type.
#   <exec>/pace/research/CL2_submit.sh analysis TIER [JOBID:JOBID]   CPU, afterany those jobs if given
#   <exec>/pace/research/CL2_submit.sh tests          CPU
# main, analysis: only from a research-CL2-design-frozen-* or -deviation-* tag. A main job may be submitted twice in all;
# the second resumes. Output: /storage/ice1/2/1/gmat3/research/CL2/runs/r1. Log: CL2/jobs.txt.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
ROOT=/storage/ice1/2/1/gmat3/research/CL2; RUN="${ROOT}/runs/r1"
TAG="$(git -C "${CODE}" describe --exact-match --tags HEAD 2>/dev/null || true)"
[[ "${TAG}" =~ ^research-CL2-(smoke|design-frozen|deviation)- ]] || { echo "not at a research-CL2-* tag"; exit 1; }
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "run me from ${ROOT}/exec/${TAG}"; exit 1; }
[[ -z "$(git -C "${CODE}" status --porcelain)" ]] || { echo "dirty exec dir"; exit 1; }
CMD="${1:?command}"
mkdir -p "${ROOT}/logs" "${RUN}"
touch "${ROOT}/jobs.txt"
COMMON=(-A coc -q coc-ice "--nice=${CL2_NICE:-500}" --deadline=2026-12-16T21:00:00)
# parentheses, not brackets; the job checks the card's name and memory again before it loads anything
G48=(-p ice-gpu,coc-gpu --gres=gpu:1 "--constraint=(gpu-l40s|gpu-h100|gpu-h200)" --mem=64G)
# fp32 evaluation: only the cards whose fp32 rate is measured (H200) or that share its compute (H100)
GF32=(-p ice-gpu --gres=gpu:1 "--constraint=(gpu-h100|gpu-h200)" --mem=64G)
G80=(-p ice-gpu,coc-gpu --gres=gpu:1 "--constraint=(A100-80GB|gpu-h100|gpu-h200)" --mem=128G)
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
sub() {  # <label> <stage> <models> <tier> <h:mm:ss> sbatch-args... -> job id
  local label="$1" stage="$2" models="$3" tier="$4" t="$5" id script=CL2_gpu.sbatch mib=45000
  [[ "${models}" == *27b* ]] && mib=80000
  shift 5
  [[ "${stage}" == tests || "${stage}" == analysis ]] && script=CL2_cpu.sbatch
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       CL2_CODE="${CODE}" CL2_RUN="${RUN}" CL2_STAGE="${stage}" CL2_MODELS="${models}" CL2_TIER="${tier}" \
       CL2_LIMIT_S="$(secs "${t}")" CL2_MIN_MIB="${mib}" sbatch --parsable --export=ALL "${COMMON[@]}" -t "${t}" -J "PAS-CL2-${label}" "$@" \
       "${CODE}/pace/research/${script}") || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git -C "${CODE}" rev-parse --short HEAD) label=${label} ${id} models=${models} tier=${tier} -t ${t} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
times() { grep -c " label=$1 " "${ROOT}/jobs.txt" || true; }
frozen() { [[ "${TAG}" =~ ^research-CL2-(design-frozen|deviation)- ]] || { echo "${CMD} needs a frozen or deviation tag"; exit 1; }; }
case "${CMD}" in
  tests) sub tests tests none none 0:40:00 -p ice-cpu ;;
  smoke) (( $(times smoke) < 2 )) || { echo "smoke already submitted twice"; exit 1; }
    sub smoke smoke llama3.1-8b:qwen3-8b:qwen3.5-9b none 0:40:00 "${G48[@]}" ;;
  main) frozen; TIER="${2:?tier}"; JOB="${3:?job}"; T="${4:?limit h:mm:ss}"
    [[ "${TIER}" == minimal || "${TIER}" == preferred ]] || { echo "unknown tier"; exit 1; }
    if grep -E " label=main-[A-Z] .* tier=" "${ROOT}/jobs.txt" | grep -qv " tier=${TIER} "; then echo "another tier was already submitted"; exit 1; fi
    (( $(times "main-${JOB}") < 2 )) || { echo "job ${JOB} already submitted twice"; exit 1; }
    case "${JOB}" in
      A) M=qwen3-8b ST=main; R=("${GF32[@]}") ;; B) M=llama3.1-8b ST=main; R=("${GF32[@]}") ;;
      C) M=qwen3.5-9b ST=main; R=("${GF32[@]}") ;;
      D) [[ "${TIER}" == preferred ]] || { echo "Qwen3.8-27B is in the preferred tier only"; exit 1; }
         M=qwen3.8-27b ST=all; R=("${G80[@]}") ;;
      *) echo "unknown job"; exit 1 ;;
    esac
    META="${RUN}/gate/${M}/run_meta.json"          # scores of one model must come from one card type
    if [[ -f "${META}" ]]; then
      case "$(grep '"gpu"' "${META}")" in
        *L40S*) K=gpu-l40s ;; *H100*) K=gpu-h100 ;; *H200*) K=gpu-h200 ;; *A100*) K=A100-80GB ;; *) echo "unknown card in ${META}"; exit 1 ;;
      esac
      R+=("--constraint=${K}")                     # the later option replaces the earlier one
    fi
    sub "main-${JOB}" "${ST}" "${M}" "${TIER}" "${T}" "${R[@]}" ;;
  analysis) frozen; TIER="${2:?tier}"; dep=(); [[ -n "${3:-}" ]] && dep=("--dependency=afterany:$3")
    sub analysis analysis none "${TIER}" 1:00:00 -p ice-cpu ${dep[@]+"${dep[@]}"} ;;
  *) echo "unknown command"; exit 1 ;;
esac
