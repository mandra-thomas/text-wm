#!/usr/bin/env bash
# HCX submission, by the session lead only, from the ICE login node. Adapted from pace/research/HC_submit.sh.
#   bash pace/research/HCX_submit.sh prepare TAG       # inside a git clone: exports TAG to ${ROOT}/exec/TAG (manifest;
#                                                       # files read-only, logs/ and .cache/ writable)
#   ${ROOT}/exec/TAG/pace/research/HCX_submit.sh main-llama     # llama3.1-8b, all 2,973 states
#   ${ROOT}/exec/TAG/pace/research/HCX_submit.sh main-mistral   # mistral-7b-v0.3, all 2,973 states
#   ${ROOT}/exec/TAG/pace/research/HCX_submit.sh smoke-llama|smoke-mistral   # optional: 30 seeded states, 0:30:00
# Resume after a partial job (exit 3), a node failure or a timeout: the same command with HCX_RESUBMIT=1. It is refused
# while a job of the stage is active, and allowed at most twice per stage and tag; the scorer skips finished states.
# Swapped-task job, later and under its own tag research-HCX-swap-frozen-* (HCX_design.md section 12):
#   HCX_MAIN_TAG=<scoring tag> [HCX_AFTER=<main job id>] ${ROOT}/exec/TAG/pace/research/HCX_submit.sh swap-llama
#   (same for swap-mistral). Refused unless that main stage was submitted under HCX_MAIN_TAG; while the main run is not
#   COMPLETE, HCX_AFTER must be its latest job (after a resume: the resumed one), and the swapped job waits for it.
# HCX_TIME=H:MM:SS overrides the main limit. Default 5:00:00: 139,718 scores at the smoke's 0.0914 s (L40S) are 3.55 h,
# plus load and bookkeeping about 0.15 h, plus 30%.
# Tags: research-HCX-smoke-*, research-HCX-scoring-frozen-*, research-HCX-design-frozen-*, research-HCX-deviation-*.
set -euo pipefail
ROOT="${HCX_ROOT:-/storage/ice1/2/1/gmat3/research/HCX}"
STAGE="${1:?stage}"
if [[ "${STAGE}" == prepare ]]; then
  TAG="${2:?tag}"
  [[ "${TAG}" =~ ^research-HCX-(smoke|scoring-frozen|swap-frozen|design-frozen|deviation)- ]] || { echo "tag ${TAG} is not an HCX tag"; exit 1; }
  git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null || { echo "tag ${TAG} not found in this clone"; exit 1; }
  D="${ROOT}/exec/${TAG}"
  [[ ! -e "${D}" ]] || { echo "${D} exists; exec dirs are immutable"; exit 1; }
  mkdir -p "${ROOT}/exec" "${ROOT}/runs" "${ROOT}/logs"
  T="${D}.tmp.$$"; mkdir -p "${T}"
  git archive "${TAG}" | tar -x -C "${T}"
  echo "${TAG}" > "${T}/.hcx_tag"
  git rev-parse "${TAG}^{commit}" > "${T}/.hcx_commit"
  (cd "${T}" && find . -type f ! -name .hcx_manifest.sha256 -print0 | sort -z | xargs -0 sha256sum > .hcx_manifest.sha256)
  mkdir -p "${T}/logs" "${T}/.cache"
  find "${T}" -type f -exec chmod a-w {} +
  mv "${T}" "${D}"
  echo "prepared ${D} ($(git rev-parse --short "${TAG}^{commit}"))"
  exit 0
fi
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG=$(cat "${CODE}/.hcx_tag" 2>/dev/null) || { echo "not an exec dir (no .hcx_tag)"; exit 1; }
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "code dir ${CODE} is not ${ROOT}/exec/${TAG}"; exit 1; }
(cd "${CODE}" && sha256sum -c --quiet .hcx_manifest.sha256) || { echo "exec dir modified; refusing"; exit 1; }
if [[ "${STAGE}" == main-* ]]; then
  [[ "${TAG}" =~ ^research-HCX-(scoring-frozen|design-frozen|deviation)- ]] || { echo "stage ${STAGE} needs a frozen tag"; exit 1; }
fi
if [[ "${STAGE}" == swap-* ]]; then
  [[ "${TAG}" =~ ^research-HCX-swap-frozen- ]] || { echo "stage ${STAGE} needs a swap-frozen tag"; exit 1; }
  [[ "${HCX_MAIN_TAG:-}" =~ ^research-HCX-scoring-frozen- ]] || { echo "set HCX_MAIN_TAG to the main run's tag"; exit 1; }
  [[ -z "${HCX_AFTER:-}" || "${HCX_AFTER}" =~ ^[0-9]+$ ]] || { echo "HCX_AFTER must be a job id"; exit 1; }
fi
LOG="${ROOT}/jobs.txt"
touch "${LOG}"

rows() {  # the log lines of this tag and stage (none is not an error)
  grep -F " ${TAG} stage=$1 " "${LOG}" || true
}
guard() {
  local n active id
  n=$(rows "$1" | wc -l)
  if (( n == 0 )); then return 0; fi
  [[ "${HCX_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted under ${TAG}; HCX_RESUBMIT=1 to resume"; exit 1; }
  if (( n >= 3 )); then echo "stage $1 already resubmitted twice"; exit 1; fi
  active=$(squeue -h -u "${USER}" -o %i) || { echo "squeue failed; not submitting"; exit 1; }
  for id in $(rows "$1" | sed -n 's/.* job=\([0-9][0-9]*\) .*/\1/p'); do
    if grep -qx "${id}" <<< "${active}"; then echo "job ${id} of stage $1 is still active"; exit 1; fi
  done
}
need_main() {  # the swapped job may be queued only behind a main run of this model that exists under HCX_MAIN_TAG
  local main="main-$1" model=$2 last
  [[ -d "${ROOT}/exec/${HCX_MAIN_TAG}" ]] || { echo "no exec dir for main tag ${HCX_MAIN_TAG} (mistyped?)"; exit 1; }
  last=$( { grep -F " ${HCX_MAIN_TAG} stage=${main} " "${LOG}" || true; } | tail -n 1 | sed -n 's/.* job=\([0-9][0-9]*\) .*/\1/p')
  [[ -n "${last}" ]] || { echo "stage ${main} was never submitted under ${HCX_MAIN_TAG}"; exit 1; }
  if [[ -f "${ROOT}/runs/${HCX_MAIN_TAG}/main/${model}/COMPLETE" ]]; then HCX_AFTER=""; return 0; fi
  [[ "${HCX_AFTER:-}" == "${last}" ]] || { echo "the main run is not COMPLETE; set HCX_AFTER=${last} (its latest job)"; exit 1; }
}
sub() {  # stage model run max_states time
  local stage=$1 model=$2 run=$3 maxs=$4 t=$5 script=${6:-HCX_score.sbatch} secs id
  local dep=()
  if [[ -n "${HCX_AFTER:-}" && "${stage}" == swap-* ]]; then dep=(--dependency="afterok:${HCX_AFTER}" --kill-on-invalid-dep=yes); fi
  [[ "${t}" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "time '${t}' is not H:MM:SS"; exit 1; }
  secs=$(awk -F: '{print ($1*3600)+($2*60)+$3}' <<< "${t}")
  id=$(HCX_CODE="${CODE}" HCX_MODEL="${model}" HCX_RUN="${run}" HCX_MAX_STATES="${maxs}" HCX_LIMIT_S="${secs}" \
       HCX_MAIN_DIR="${ROOT}/runs/${HCX_MAIN_TAG:-none}/main" \
       sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-gpu,coc-gpu --constraint=gpu-l40s --nice=500 \
       --deadline=2026-12-16T21:00:00 ${dep[@]+"${dep[@]}"} -t "${t}" -J "PAS-HCX-${stage}" \
       -o "${ROOT}/logs/%x_%j.out" -e "${ROOT}/logs/%x_%j.err" "${CODE}/pace/research/${script}") \
    || { echo "sbatch failed; nothing logged"; exit 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unexpected sbatch reply '${id}'"; exit 1; }
  echo "$(date '+%F %T') ${TAG} stage=${stage} job=${id} model=${model} run=${run} t=${t}" >> "${LOG}"
  echo "submitted ${stage}: job ${id}"
}
MAIN_T="${HCX_TIME:-5:00:00}"
case "${STAGE}" in
  smoke-llama)   guard smoke-llama;   sub smoke-llama   llama3.1-8b     smoke 30 0:30:00 ;;
  smoke-mistral) guard smoke-mistral; sub smoke-mistral mistral-7b-v0.3 smoke 30 0:30:00 ;;
  main-llama)    guard main-llama;    sub main-llama    llama3.1-8b     main 0 "${MAIN_T}" ;;
  main-mistral)  guard main-mistral;  sub main-mistral  mistral-7b-v0.3 main 0 "${MAIN_T}" ;;
  swap-llama)    need_main llama llama3.1-8b;       guard swap-llama;    sub swap-llama    llama3.1-8b     swapped 0 "${HCX_TIME:-2:30:00}" HCX_swap.sbatch ;;
  swap-mistral)  need_main mistral mistral-7b-v0.3; guard swap-mistral;  sub swap-mistral  mistral-7b-v0.3 swapped 0 "${HCX_TIME:-2:30:00}" HCX_swap.sbatch ;;
  *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
