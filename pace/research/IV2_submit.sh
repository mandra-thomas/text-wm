#!/usr/bin/env bash
# IV2 submission, from the ICE login node, by the coordinator after the owner's approval and a ledger reservation.
# The helper runs from an immutable per-tag execution directory and takes the code directory from its own location:
#   TAG=research-IV2-frozen-YYYY-MM-DD
#   git clone --branch "$TAG" --depth 1 <repo or bundle> /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
#   /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"/pace/research/IV2_submit.sh smoke
# An execution directory is never re-checked-out; a deviation is a new tag in a new directory.
#   smoke                 GPU, 0:30: contrast-blind smoke of Qwen3-8B (timing, lengths, masses, hook checks; no contrast)
#   main [minimal|expanded]  one GPU job per model (all stages: loc, s0, dirs, s2), then one CPU analysis job per model
#                            (afterok); refuses without a smoke report of every model in the plan
#   analyse MODEL         CPU analysis alone (only if no metrics.json exists)
#   status                queue and markers
# Every job: -A coc -q coc-ice, --nice=${IV2_NICE:-0}, --deadline=2026-12-16T21:00:00; GPU jobs -p ice-gpu with a
# bracketed constraint (ICE appends &cuda13). Every submission is logged in ${ROOT}/jobs.txt.
set -euo pipefail
BASE=/storage/ice1/2/1/gmat3/research/IV2
ROOT="${BASE}/runs"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
case "${CODE}" in "${BASE}/exec/"*) ;; *) echo "run from an execution directory under ${BASE}/exec/: refused"; exit 1 ;; esac
cd "${CODE}"
TAG="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
[[ "${TAG}" =~ ^research-IV2- ]] || { echo "not at a research-IV2-* tag: refused"; exit 1; }
[[ "$(basename "${CODE}")" == "${TAG}" ]] || { echo "execution directory name is not the tag: refused"; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=normal)" ]] || { echo "dirty checkout: refused"; exit 1; }
mkdir -p "${ROOT}/logs"
NICE="${IV2_NICE:-0}"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00)
GPU=(-p ice-gpu --gres=gpu:1 "--constraint=${IV2_CONSTRAINT:-(gpu-l40s)}" --cpus-per-task=6 --mem=96G)
CPU=(-p ice-cpu --cpus-per-task=4 --mem=48G)
sub() {  # sub STAGE MODEL sbatch-args... ; prints the job id and logs the submission
  local stage="$1" model="$2"; shift 2
  local id
  id=$(env IV2_CODE="${CODE}" IV2_ROOT="${ROOT}" IV2_MODEL="${model}" IV2_STAGE="${stage}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" -o "${ROOT}/logs/IV2_${stage}_${model}_%j.out" \
       -e "${ROOT}/logs/IV2_${stage}_${model}_%j.err" "$@" pace/research/IV2_job.sbatch) || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) ${stage} ${model} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
already() { [[ -f "${ROOT}/jobs.txt" ]] && grep -qE " $1 $2 [0-9]+ sbatch" "${ROOT}/jobs.txt"; }
models_of() { python3 -c 'import sys; sys.path.insert(0, "."); from wf.research.iv2.plan import MODELS; print(" ".join(MODELS[sys.argv[1]]))' "$1"; }
case "${1:?smoke|main|analyse|status}" in
  smoke)
    already smoke qwen3-8b && { echo "smoke already submitted"; exit 1; }
    sub smoke qwen3-8b "${GPU[@]}" -t 0:30:00 -J IV2-smoke ;;
  main)
    PLAN="${2:-minimal}"
    for m in $(models_of "${PLAN}"); do
      [[ -f "${ROOT}/smoke/${m}/smoke_report.json" || "${m}" != qwen3-8b ]] || { echo "no smoke report for ${m}: refused"; exit 1; }
      already all "${m}" && { echo "${m}: main already submitted"; continue; }
      T="${IV2_TIME:-6:00:00}"
      g=$(sub all "${m}" "${GPU[@]}" -t "${T}" -J "IV2-${m}") || { echo "submission failed"; exit 1; }
      a=$(sub analysis "${m}" "${CPU[@]}" -t 2:00:00 -J "IV2-an-${m}" --dependency=afterok:"${g}") \
        || { scancel "${g}"; echo "analysis submission failed; ${g} cancelled"; exit 1; }
      echo "${m}: gpu ${g} analysis ${a}"
    done ;;
  analyse)
    M="${2:?model}"
    [[ ! -f "${ROOT}/${M}/analysis/metrics.json" ]] || { echo "metrics.json exists: the analysis runs once"; exit 1; }
    sub analysis "${M}" "${CPU[@]}" -t 2:00:00 -J "IV2-an-${M}" ;;
  status)
    squeue -u "$(whoami)" -o '%.10i %.20j %.8T %.10M %.6D %R' | grep -E 'IV2|JOBID' || true
    find "${ROOT}" -maxdepth 4 -name 'DONE.json' -o -maxdepth 4 -name 'smoke_report.json' | sort ;;
  *) echo "unknown command"; exit 1 ;;
esac
