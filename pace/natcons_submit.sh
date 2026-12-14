#!/usr/bin/env bash
# natcons submission from the ICE login node, in the tagged checkout ${NC_ROOT}/code, by the coordinator only.
#   pace/natcons_submit.sh smoke        # contrast-blind timing smoke (any research-natcons-* smoke tag):
#                                       #   anchor: 4 models x 30 states (seeded spread), one 48 GB+ GPU, 0:30
#                                       #   strong: one job per model, 15 states, node-local weight download first:
#                                       #   qwen3.5-9b 48 GB+ GPU 0:50; qwen3.8-27b and gemma4-31b-it 80 GB GPU 1:05
#                                       #   NC_SMOKE_PART=strong submits only the three stronger-model jobs
#   pace/natcons_submit.sh anchor       # anchor roster, withlist population (NC_SHARDS jobs, default 2, NC_TIME 2:30:00)
#   pace/natcons_submit.sh strong       # stronger roster, withlist population (one job per model)
#   pace/natcons_submit.sh nolist       # secondary population, anchor roster, one job per model (only if asked)
#   pace/natcons_submit.sh analysis RUN # CPU analysis of runs/RUN (RUN = main | nolist), afterany on its jobs
# Every job: -A coc -q coc-ice --nice=${NC_NICE:-0} --deadline=2026-12-16T21:00:00. Every stage but smoke needs a
# research-natcons-(design-frozen|deviation)-* tag; all need a clean tree. jobs.txt lines are
#   date time tag sha stage=<stage> sub=<submission id> <job id> sbatch ...
# A stage is submitted once; NC_RESUBMIT=1 allows ONE further submission of it (to resume partial scoring from the
# done markers), only when none of its earlier jobs is queued or running.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/natcons
cd "${ROOT}/code"
TAG=$(git describe --exact-match --tags HEAD 2>/dev/null) || { echo "not at a tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
STAGE="${1:?stage}"
if [[ "${STAGE}" == smoke ]]; then
  [[ "${TAG}" =~ ^research-natcons-(smoke|design-frozen|deviation)- ]] || { echo "tag ${TAG} cannot run the smoke"; exit 1; }
else
  [[ "${TAG}" =~ ^research-natcons-(design-frozen|deviation)- ]] || { echo "stage ${STAGE} needs a design-frozen or deviation tag, not ${TAG}"; exit 1; }
fi
mkdir -p "${ROOT}/logs" "${ROOT}/runs" "${ROOT}/analysis"
touch "${ROOT}/jobs.txt"
COMMON=(-A coc -q coc-ice "--nice=${NC_NICE:-0}" --deadline=2026-12-16T21:00:00)
ANCHOR="qwen3-8b olmo2-7b llama3.1-8b mistral-7b-v0.3"
STRONG9="qwen3.5-9b"
STRONG80="qwen3.8-27b gemma4-31b-it"
C48="(gpu-l40s|gpu-a40|gpu-h100|gpu-h200)"   # brackets: ICE appends &cuda13 to the constraint
C80="(gpu-h100|gpu-h200)"
SUBID="$(date +%s)$$"
job_ids() {  # job ids logged for a stage (all submissions)
  { grep -oE "stage=$1 sub=[0-9]+ [0-9]+ " "${ROOT}/jobs.txt" || true; } | awk '{print $3}' | sort -u
}
active() {  # those still queued or running
  comm -12 <(job_ids "$1") <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' '
}
guard() {
  local n_sub
  n_sub=$( { grep -oE "stage=$1 sub=[0-9]+ " "${ROOT}/jobs.txt" || true; } | sort -u | wc -l)
  if (( n_sub > 0 )); then
    [[ "${NC_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted ${n_sub} time(s); NC_RESUBMIT=1 to resume it once"; exit 1; }
    (( n_sub < 2 )) || { echo "stage $1 was already resubmitted once"; exit 1; }
    local a; a=$(active "$1"); [[ -z "${a// /}" ]] || { echo "earlier jobs of stage $1 still queued or running: ${a}"; exit 1; }
  fi
}
sub() {  # stage, then sbatch arguments; prints the job id and logs it
  local stage=$1; shift
  local id
  id=$(env -u NC_DEV -u WF_MOCK_SCORE NC_STAGE="${stage%%-*}" NC_ROOT="${ROOT}" NC_CODE="${ROOT}/code" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) stage=${stage} sub=${SUBID} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
score_job() {  # stage run models pops shard max_states time constraint mem margin reserve
  local stage=$1 run=$2 models=$3 pops=$4 shard=$5 maxs=$6 t=$7 cons=$8 mem=$9 margin=${10} reserve=${11}
  local secs; secs=$(echo "${t}" | awk -F: '{print $1*3600+$2*60+$3}')
  NC_MODELS="${models}" NC_RUN="${run}" NC_POPS="${pops}" NC_SHARD="${shard}" NC_MAX_STATES="${maxs}" \
    NC_LIMIT_S="${secs}" NC_MARGIN="${margin}" NC_LOAD_RESERVE="${reserve}" \
    sub "${stage}" -p ice-gpu -t "${t}" --constraint="${cons}" --mem="${mem}" pace/natcons_score.sbatch
}
case "${STAGE}" in
  smoke)
    # NC_SMOKE_PART=strong (with NC_RESUBMIT=1) resubmits only the stronger roster, e.g. after its anchor half passed
    guard smoke
    part="${NC_SMOKE_PART:-all}"
    [[ "${part}" == all || "${part}" == strong ]] || { echo "NC_SMOKE_PART must be all or strong"; exit 1; }
    if [[ "${part}" == all ]]; then
      score_job smoke smoke "${ANCHOR}" withlist 0/1 30 0:30:00 "${C48}" 64G 240 180
    fi
    # one job per stronger model, each downloading its weights to node-local disk first (2.5 to 39 minutes in wave B)
    score_job smoke smoke "${STRONG9}" withlist 0/1 15 0:50:00 "${C48}" 96G 300 0
    for m in ${STRONG80}; do
      score_job smoke smoke "${m}" withlist 0/1 15 1:05:00 "${C80}" 160G 300 0
    done ;;
  anchor)
    guard anchor
    n=${NC_SHARDS:-2}
    for ((i = 0; i < n; i++)); do
      score_job anchor main "${ANCHOR}" withlist "${i}/${n}" 0 "${NC_TIME:-2:30:00}" "${C48}" 64G 300 240
    done ;;
  strong)
    guard strong
    score_job strong main "${STRONG9}" withlist 0/1 0 "${NC_TIME9:-2:30:00}" "${C48}" 96G 300 0
    for m in ${STRONG80}; do
      score_job strong main "${m}" withlist 0/1 0 "${NC_TIME80:-3:45:00}" "${C80}" 160G 900 0
    done ;;
  nolist)
    guard nolist
    for m in ${ANCHOR}; do
      score_job nolist nolist "${m}" nolist 0/1 0 "${NC_TIME:-3:00:00}" "${C48}" 64G 300 240
    done ;;
  analysis)
    run=${2:?run name}
    guard "analysis-${run}"
    # the smoke is read only by wf.research.natcons.smoke_readout (contrast-blind); it has no analysis stage
    case "${run}" in main) st="anchor|strong" ;; nolist) st="nolist" ;; *) echo "unknown run (main or nolist)"; exit 1 ;; esac
    deps=$( { grep -oE "stage=(${st}) sub=[0-9]+ [0-9]+ " "${ROOT}/jobs.txt" || true; } | awk '{print $3}' | sort -u | paste -sd: -)
    dep=(); [[ -n "${deps}" ]] && dep=(--dependency=afterany:"${deps}")
    pops=withlist; [[ "${run}" == nolist ]] && pops=nolist
    NC_RUN="${run}" NC_POPS="${pops}" sub "analysis-${run}" -p ice-cpu "${dep[@]}" pace/natcons_analysis.sbatch ;;
  *) echo "unknown stage"; exit 1 ;;
esac
