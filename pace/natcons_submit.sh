#!/usr/bin/env bash
# natcons submission from the ICE login node, in the tagged checkout ${NC_ROOT}/code, by the coordinator only.
#   pace/natcons_submit.sh smoke        # contrast-blind timing smoke: 30 states per anchor model (one 48 GB+ GPU, 0:20)
#                                       #   and 15 per stronger model (one 80 GB GPU, 0:30); expected ~0.35 GPU-h, hard
#                                       #   cap 0.83 GPU-h by the time limits; writes runs/smoke/
#   pace/natcons_submit.sh anchor       # anchor roster, withlist population, all states (NC_SHARDS jobs, default 2)
#   pace/natcons_submit.sh strong       # stronger roster, withlist population, all states (one job per model)
#   pace/natcons_submit.sh nolist       # secondary population for the anchor roster (only if the coordinator asks)
#   pace/natcons_submit.sh analysis RUN # CPU analysis of runs/RUN (afterany on that run's logged jobs)
# Every job: -A coc -q coc-ice --nice=${NC_NICE:-0} --deadline=2026-12-16T21:00:00. Requires the research-natcons-* tag
# and a clean tree. A stage is never submitted twice: jobs.txt is checked first (NC_RESUBMIT=1 allows one resubmission
# of a stage whose earlier jobs have all ended, e.g. to resume a partial scoring run from its done markers).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/natcons
cd "${ROOT}/code"
TAG=$(git describe --exact-match --tags HEAD 2>/dev/null) || { echo "not at a tag"; exit 1; }
[[ "${TAG}" =~ ^research-natcons- ]] || { echo "not at a research-natcons-* tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs" "${ROOT}/runs" "${ROOT}/analysis"
touch "${ROOT}/jobs.txt"
COMMON=(-A coc -q coc-ice "--nice=${NC_NICE:-0}" --deadline=2026-12-16T21:00:00)
ANCHOR="qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b"
STRONG9="qwen3.5-9b"
STRONG80="qwen3.8-27b gemma4-31b-it"
active() {
  local ids q
  ids=$(awk '{print $5}' "${ROOT}/jobs.txt" | grep -E '^[0-9]+$' | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}
guard() {  # stage label
  if grep -q " stage=$1 " "${ROOT}/jobs.txt"; then
    [[ "${NC_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted (jobs.txt); NC_RESUBMIT=1 to resume it"; exit 1; }
    local a; a=$(active); [[ -z "${a// /}" ]] || { echo "earlier natcons jobs still queued or running: ${a}"; exit 1; }
    [[ $(grep -c " stage=$1 " "${ROOT}/jobs.txt") -lt 2 ]] || { echo "stage $1 was already resubmitted once"; exit 1; }
  fi
}
sub() {  # stage, then sbatch arguments; prints the job id and logs it
  local stage=$1; shift
  local id
  id=$(env -u NC_DEV -u WF_MOCK_SCORE NC_ROOT="${ROOT}" NC_CODE="${ROOT}/code" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) stage=${stage} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
score_job() {  # stage run models pops shard max_states time constraint mem
  local stage=$1 run=$2 models=$3 pops=$4 shard=$5 maxs=$6 t=$7 cons=$8 mem=$9
  local secs; secs=$(echo "${t}" | awk -F: '{print $1*3600+$2*60+$3}')
  NC_MODELS="${models}" NC_RUN="${run}" NC_POPS="${pops}" NC_SHARD="${shard}" NC_MAX_STATES="${maxs}" NC_LIMIT_S="${secs}" \
    sub "${stage}" -p ice-gpu -t "${t}" --constraint="${cons}" --mem="${mem}" pace/natcons_score.sbatch
}
case "${1:?stage}" in
  smoke)
    guard smoke
    score_job smoke smoke "${ANCHOR}" withlist 0/1 30 0:20:00 "gpu-l40s|gpu-a40|gpu-h100|gpu-h200" 64G
    score_job smoke smoke "${STRONG9} ${STRONG80}" withlist 0/1 15 0:30:00 "gpu-h100|gpu-h200" 160G ;;
  anchor)
    guard anchor
    n=${NC_SHARDS:-2}
    for ((i = 0; i < n; i++)); do
      score_job anchor main "${ANCHOR}" withlist "${i}/${n}" 0 "${NC_TIME:-3:00:00}" "gpu-l40s|gpu-a40|gpu-h100|gpu-h200" 64G
    done ;;
  strong)
    guard strong
    score_job strong main "${STRONG9}" withlist 0/1 0 "${NC_TIME9:-1:30:00}" "gpu-l40s|gpu-a40|gpu-h100|gpu-h200" 64G
    for m in ${STRONG80}; do
      score_job strong main "${m}" withlist 0/1 0 "${NC_TIME80:-3:00:00}" "gpu-h100|gpu-h200" 160G
    done ;;
  nolist)
    guard nolist
    score_job nolist nolist "${ANCHOR}" nolist 0/1 0 "${NC_TIME:-4:00:00}" "gpu-l40s|gpu-a40|gpu-h100|gpu-h200" 64G ;;
  analysis)
    run=${2:?run name}
    guard "analysis-${run}"
    case "${run}" in smoke) st="smoke" ;; main) st="anchor|strong" ;; nolist) st="nolist" ;; *) echo "unknown run"; exit 1 ;; esac
    deps=$(grep -E " stage=(${st}) " "${ROOT}/jobs.txt" | awk '{print $5}' | paste -sd: -)
    dep=(); [[ -n "${deps}" ]] && dep=(--dependency=afterany:"${deps}")
    pops=withlist; [[ "${run}" == nolist ]] && pops=nolist
    NC_RUN="${run}" NC_POPS="${pops}" sub "analysis-${run}" -p ice-cpu "${dep[@]}" pace/natcons_analysis.sbatch ;;
  *) echo "unknown stage"; exit 1 ;;
esac
