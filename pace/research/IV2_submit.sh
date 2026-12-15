#!/usr/bin/env bash
# IV2 submission, from the ICE login node, by the coordinator after the owner's approval and a ledger reservation.
# The helper runs from an immutable per-tag execution directory and takes the code directory from its own location:
#   TAG=research-IV2-frozen-YYYY-MM-DD
#   git clone --branch "$TAG" --depth 1 <repo or bundle> /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
#   /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"/pace/research/IV2_submit.sh smoke
# An execution directory is never re-checked-out; a deviation is a new tag in a new directory.
#   smoke [MODEL]         GPU, 0:30: contrast-blind smoke (timing, lengths, masses, hook checks; no contrast), default
#                         qwen3-8b; once per model and tag
#   main [minimal|expanded]  one GPU job per model (all stages: loc, s0, dirs, s2), then one CPU analysis job per model
#                            (afterok); refuses unless every model of the plan has a smoke report with "pass": true
#   resume MODEL          after a timeout or crash: refuses while a job of the model is queued or running, or when every
#                         stage is done; cancels the model's pending analysis, resubmits the GPU job (it resumes from the
#                         saved units) and a new afterok analysis; logs a RESUBMIT line
#   analyse MODEL         CPU analysis alone (only if no metrics.json exists)
#   status                queue and markers
# Every job: -A coc -q coc-ice, --nice=${IV2_NICE:-0} (the brief's value; the coordinator may set IV2_NICE to the program's
# queue tier), --deadline=2026-12-16T21:00:00; GPU jobs -p ice-gpu with a bracketed constraint (ICE appends &cuda13).
# The GPU time limit is IV2_TIME (default 7:00:00; set it to the smoke's suggested_time_limit_h). Every submission is
# logged in ${ROOT}/jobs.txt.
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
smoke_pass() { python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' \
                 "${ROOT}/smoke/$1/smoke_report.json" 2>/dev/null; }
queued() { squeue -h -u "$(whoami)" -o '%j' | grep -qE "^IV2-$1\$"; }
gpu_and_analysis() {  # gpu_and_analysis MODEL : submits the GPU job and its afterok analysis; prints both ids
  local m="$1" g a
  g=$(sub all "${m}" "${GPU[@]}" -t "${IV2_TIME:-7:00:00}" -J "IV2-${m}") || { echo "submission failed"; return 1; }
  a=$(sub analysis "${m}" "${CPU[@]}" -t 2:00:00 -J "IV2-an-${m}" --dependency=afterok:"${g}") \
    || { scancel "${g}"; echo "analysis submission failed; ${g} cancelled"; return 1; }
  echo "${m}: gpu ${g} analysis ${a}"
}
models_of() { python3 -c 'import sys; sys.path.insert(0, "."); from wf.research.iv2.plan import MODELS; print(" ".join(MODELS[sys.argv[1]]))' "$1"; }
case "${1:?smoke|main|analyse|status}" in
  smoke)
    M="${2:-qwen3-8b}"
    already smoke "${M}" && { echo "smoke of ${M} already submitted"; exit 1; }
    sub smoke "${M}" "${GPU[@]}" -t 0:30:00 -J "IV2-smoke-${M}" ;;
  main)
    PLAN="${2:-minimal}"
    for m in $(models_of "${PLAN}"); do
      smoke_pass "${m}" || { echo "no passing smoke report for ${m}: refused"; exit 1; }
    done
    for m in $(models_of "${PLAN}"); do
      already all "${m}" && { echo "${m}: main already submitted (use resume)"; continue; }
      gpu_and_analysis "${m}" || exit 1
    done ;;
  resume)
    M="${2:?model}"
    already all "${M}" || { echo "${M}: no main submission to resume"; exit 1; }
    queued "${M}" && { echo "${M}: a GPU job is queued or running: refused"; exit 1; }
    [[ -f "${ROOT}/${M}/s2/ls/DONE.json" && -f "${ROOT}/${M}/s2/sb/DONE.json" ]] && { echo "${M}: every stage is done"; exit 1; }
    for j in $(squeue -h -u "$(whoami)" -o '%i %j' | awk -v n="IV2-an-${M}" '$2 == n {print $1}'); do scancel "${j}"; done
    echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) RESUBMIT ${M}" >> "${ROOT}/jobs.txt"
    gpu_and_analysis "${M}" || exit 1 ;;
  analyse)
    M="${2:?model}"
    [[ ! -f "${ROOT}/${M}/analysis/metrics.json" ]] || { echo "metrics.json exists: the analysis runs once"; exit 1; }
    sub analysis "${M}" "${CPU[@]}" -t 2:00:00 -J "IV2-an-${M}" ;;
  status)
    squeue -u "$(whoami)" -o '%.10i %.20j %.8T %.10M %.6D %R' | grep -E 'IV2|JOBID' || true
    find "${ROOT}" -maxdepth 4 -name 'DONE.json' -o -maxdepth 4 -name 'smoke_report.json' | sort ;;
  *) echo "unknown command"; exit 1 ;;
esac
