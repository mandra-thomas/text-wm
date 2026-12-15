#!/usr/bin/env bash
# Item C submission (notes/research/harm_causal_gpu_design.md), by the coordinator only, from the ICE login node.
#   bash pace/research/HC_submit.sh prepare TAG        # run inside a git clone at any commit: exports TAG into the
#                                                       # immutable exec dir ${ROOT}/exec/TAG (read-only, manifest)
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh smoke   # contrast-blind smoke: qwen3-8b, 30 seeded states, 0:30
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh min     # qwen3-8b, all 2,973 states, one job (needs a design-frozen tag)
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh expanded  # llama3.1-8b and mistral-7b-v0.3, one job each (frozen tag)
# The helper derives its code dir from its own location and refuses unless that is ${ROOT}/exec/<its tag>. Every job:
# -A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00, bracketed GPU constraint. A stage is submitted
# once; HC_RESUBMIT=1 allows one resubmission to resume from the done markers when none of its jobs is active.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/HC
STAGE="${1:?stage}"
if [[ "${STAGE}" == prepare ]]; then
  TAG="${2:?tag}"
  [[ "${TAG}" =~ ^research-HC-(smoke|design-frozen|deviation)- ]] || { echo "tag ${TAG} is not an HC tag"; exit 1; }
  git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null || { echo "tag ${TAG} not found in this clone"; exit 1; }
  D="${ROOT}/exec/${TAG}"
  [[ ! -e "${D}" ]] || { echo "${D} exists; exec dirs are immutable"; exit 1; }
  mkdir -p "${D}" "${ROOT}/runs" "${ROOT}/logs"
  git archive "${TAG}" | tar -x -C "${D}"
  echo "${TAG}" > "${D}/.hc_tag"
  (cd "${D}" && find . -type f ! -name .hc_manifest.sha256 -print0 | sort -z | xargs -0 sha256sum > .hc_manifest.sha256)
  chmod -R a-w "${D}"
  echo "prepared ${D} ($(git rev-parse --short "${TAG}^{commit}"))"
  exit 0
fi
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG=$(cat "${CODE}/.hc_tag" 2>/dev/null) || { echo "not an exec dir (no .hc_tag)"; exit 1; }
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "code dir ${CODE} is not ${ROOT}/exec/${TAG}"; exit 1; }
(cd "${CODE}" && sha256sum -c --quiet .hc_manifest.sha256) || { echo "exec dir modified; refusing"; exit 1; }
if [[ "${STAGE}" != smoke ]]; then
  [[ "${TAG}" =~ ^research-HC-(design-frozen|deviation)- ]] || { echo "stage ${STAGE} needs a design-frozen tag"; exit 1; }
fi
touch "${ROOT}/jobs.txt"
COMMON=(-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00 --constraint="[gpu-l40s|gpu-h100|gpu-h200]")
SUBID="$(date +%s)$$"
guard() {
  local n a
  n=$( { grep -oE "stage=$1 sub=[0-9]+ " "${ROOT}/jobs.txt" || true; } | sort -u | wc -l)
  if (( n > 0 )); then
    [[ "${HC_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted; HC_RESUBMIT=1 to resume once"; exit 1; }
    (( n < 2 )) || { echo "stage $1 already resubmitted once"; exit 1; }
    a=$(comm -12 <( { grep -oE "stage=$1 sub=[0-9]+ [0-9]+ " "${ROOT}/jobs.txt" || true; } | awk '{print $3}' | sort -u) \
                 <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' ')
    [[ -z "${a// /}" ]] || { echo "jobs of stage $1 still active: ${a}"; exit 1; }
  fi
}
sub() {  # stage model run max_states time
  local stage=$1 model=$2 run=$3 maxs=$4 t=$5 secs id
  secs=$(echo "${t}" | awk -F: '{print ($1*3600)+($2*60)+$3}')
  id=$(HC_CODE="${CODE}" HC_STAGE="${stage}" HC_MODEL="${model}" HC_RUN="${run}" HC_MAX_STATES="${maxs}" \
       HC_LIMIT_S="${secs}" sbatch --parsable --export=ALL "${COMMON[@]}" -t "${t}" \
       -J "hc-${stage}-${model}" -o "${ROOT}/logs/%x_%j.out" -e "${ROOT}/logs/%x_%j.err" \
       "${CODE}/pace/research/HC_score.sbatch") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} stage=${stage} sub=${SUBID} ${id} model=${model} run=${run} t=${t}" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
case "${STAGE}" in
  smoke)    guard smoke;    sub smoke qwen3-8b smoke 30 0:30:00 ;;
  min)      guard min;      COMMON[-1]="--constraint=[gpu-h100|gpu-h200]"; sub min qwen3-8b main 0 "${HC_TIME:-3:00:00}" ;;
  expanded) guard expanded; for m in llama3.1-8b mistral-7b-v0.3; do sub expanded "${m}" main 0 "${HC_TIME:-3:30:00}"; done ;;
  *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
