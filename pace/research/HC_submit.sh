#!/usr/bin/env bash
# Item C submission (notes/research/harm_causal_gpu_design.md), by the coordinator only, from the ICE login node.
#   bash pace/research/HC_submit.sh prepare TAG        # run inside a git clone at any commit: exports TAG into the
#                                                       # immutable exec dir ${ROOT}/exec/TAG (read-only, manifest)
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh smoke   # contrast-blind smoke: llama3.1-8b, 30 seeded states, 0:30
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh min     # llama3.1-8b, all 2,973 states, one job (design-frozen tag)
#   ${ROOT}/exec/TAG/pace/research/HC_submit.sh expanded  # mistral-7b-v0.3 (archive-consistent) and qwen3-8b (plain
#                                                         # observation readout, every candidate; self-contained)
# The helper derives its code dir from its own location and refuses unless that is ${ROOT}/exec/<its tag>. Every job:
# -A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00, bracketed GPU constraint. A stage is submitted
# once per tag; HC_RESUBMIT=1 allows one resubmission to resume from the done markers when none of its jobs is active.
# Outputs: ${ROOT}/runs/<tag>/<run>/<model>/; the jobs log records the tag on every line.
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
  git rev-parse "${TAG}^{commit}" > "${D}/.hc_commit"   # provenance: a git archive has no .git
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
  n=$( { grep -F " ${TAG} " "${ROOT}/jobs.txt" | grep -oE "stage=$1 sub=[0-9]+ " || true; } | sort -u | wc -l)
  if (( n > 0 )); then
    [[ "${HC_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted; HC_RESUBMIT=1 to resume once"; exit 1; }
    (( n < 2 )) || { echo "stage $1 already resubmitted once"; exit 1; }
    a=$(comm -12 <( { grep -F " ${TAG} " "${ROOT}/jobs.txt" | grep -oE "stage=$1 sub=[0-9]+ [0-9]+ " || true; } | awk '{print $3}' | sort -u) \
                 <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' ')
    [[ -z "${a// /}" ]] || { echo "jobs of stage $1 still active: ${a}"; exit 1; }
  fi
}
sub() {  # stage model subset run max_states time
  local stage=$1 model=$2 subset=$3 run=$4 maxs=$5 t=$6 secs id
  secs=$(echo "${t}" | awk -F: '{print ($1*3600)+($2*60)+$3}')
  id=$(HC_CODE="${CODE}" HC_STAGE="${stage}" HC_MODEL="${model}" HC_SUBSET="${subset}" HC_RUN="${run}" HC_MAX_STATES="${maxs}" \
       HC_LIMIT_S="${secs}" sbatch --parsable --export=ALL "${COMMON[@]}" -t "${t}" \
       -J "hc-${stage}-${model}" -o "${ROOT}/logs/%x_%j.out" -e "${ROOT}/logs/%x_%j.err" \
       "${CODE}/pace/research/HC_score.sbatch") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} stage=${stage} sub=${SUBID} ${id} model=${model} run=${run} t=${t}" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
case "${STAGE}" in
  smoke)    guard smoke;    sub smoke llama3.1-8b stress+repro smoke 30 0:30:00 ;;
  min)      guard min;      COMMON[-1]="--constraint=[gpu-h100|gpu-h200]"
            sub min llama3.1-8b stress+repro main 0 "${HC_TIME:-3:00:00}" ;;
  expanded) guard expanded; COMMON[-1]="--constraint=[gpu-h100|gpu-h200]"
            sub expanded mistral-7b-v0.3 stress+repro main 0 "${HC_TIME:-3:00:00}"
            sub expanded qwen3-8b all main 0 "${HC_TIME:-3:00:00}" ;;
  *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
