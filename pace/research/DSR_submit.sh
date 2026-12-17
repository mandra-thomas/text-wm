#!/usr/bin/env bash
# DS-R submission script on PACE ICE, run from the immutable per-tag checkout:
#   /storage/ice1/2/1/gmat3/research/DSR/exec/<tag>/pace/research/DSR_submit.sh <cmd> [args...]
#
# Commands:
#   smoke MODEL                 10-state smoke test on 1 GPU (allowed on research-DSR-smoke-* or frozen tags)
#   main MODEL [SHARD]          Full scoring (DSR_PART=all, default SHARD=0/1; requires design-frozen/deviation tag)
#   resume MODEL [SHARD]        Resume an unfinished model/shard; refused if that job name is active
#   status                      Show job log, squeue, and completion markers (never prints scores)
#
# Overrides: DSR_PART_SLURM (default ice-gpu,coc-gpu), DSR_CONSTRAINT, DSR_TIME, DSR_DATA_PART (default all)
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CODE}/pace/research/DSR_env.sh"
LOG="${DSR_BASE}/jobs.txt"
CMD="${1:?usage: DSR_submit.sh smoke|main|resume|status [MODEL] [SHARD]}"
MODEL="${2:-}"
SHARD="${3:-0/1}"

need_frozen() {
  [[ "${DSR_TAG}" =~ ^research-DSR-(design-frozen|deviation)- ]] || {
    echo "${DSR_TAG}: ${CMD} requires a design-frozen or deviation tag"; exit 1
  }
}
active() { squeue -h -u "${USER}" -o %j | grep -cx "PAS-DSR-$1" || true; }
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }

resources() {
  local m="$1" mode="$2"
  case "${m}" in
    qwen3-8b|llama3.1-8b|mistral-7b-v0.3|olmo2-7b|qwen3.5-9b)
      if [[ "${mode}" == "smoke" ]]; then T=0:25:00; else T=2:30:00; fi
      MEM=64G; MIN_MIB=44000; CON="(gpu-l40s|A100-80GB|gpu-h100|gpu-h200)"
      ;;
    qwen3.8-27b|gemma4-31b-it)
      if [[ "${mode}" == "smoke" ]]; then T=0:35:00; else T=3:30:00; fi
      MEM=128G; MIN_MIB=79000; CON="(A100-80GB|gpu-h100|gpu-h200)"
      ;;
    *)
      echo "unknown model '${m}'"; exit 1
      ;;
  esac
  T="${DSR_TIME:-${T}}"
  SLURM_PART="${DSR_PART_SLURM:-ice-gpu,coc-gpu}"
  CON="${DSR_CONSTRAINT:-${CON}}"
  GPU_ARGS=(-p "${SLURM_PART}" --gres=gpu:1 "--mem=${MEM}" "--constraint=${CON}")
}

submit_one() {
  local lab="$1" data_part="$2" m="$3" sh="$4" t="$5"
  shift 5
  local id
  id=$(DSR_CODE_HINT="${CODE}" DSR_MODEL="${m}" DSR_PART="${data_part}" DSR_SHARD="${sh}" \
       DSR_LIMIT_S="$(secs "${t}")" DSR_MIN_MIB="${MIN_MIB}" \
       sbatch --parsable --export=ALL -A coc -q coc-ice --nice=500 -t "${t}" \
       -J "PAS-DSR-${lab}" "$@" "${CODE}/pace/research/DSR_job.sbatch") || { echo "sbatch failed"; exit 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; exit 1; }
  echo "$(date '+%F %T') ${DSR_TAG} $(git rev-parse --short HEAD) ${lab} job=${id} -t ${t} model=${m} part=${data_part} shard=${sh} $*" | tee -a "${LOG}"
}

case "${CMD}" in
  smoke)
    [[ -n "${MODEL}" ]] || { echo "usage: DSR_submit.sh smoke MODEL"; exit 1; }
    lab="smoke-${MODEL}"
    (( $(active "${lab}") == 0 )) || { echo "${lab} already queued or running"; exit 1; }
    resources "${MODEL}" smoke
    submit_one "${lab}" smoke "${MODEL}" "0/1" "${T}" "${GPU_ARGS[@]}"
    ;;
  main)
    need_frozen
    [[ -n "${MODEL}" ]] || { echo "usage: DSR_submit.sh main MODEL [SHARD]"; exit 1; }
    sh_tag="s${SHARD//\//of}"
    lab="${MODEL}-${sh_tag}"
    (( $(active "${lab}") == 0 )) || { echo "${lab} already queued or running"; exit 1; }
    resources "${MODEL}" main
    submit_one "${lab}" "${DSR_DATA_PART:-all}" "${MODEL}" "${SHARD}" "${T}" "${GPU_ARGS[@]}"
    ;;
  resume)
    need_frozen
    [[ -n "${MODEL}" ]] || { echo "usage: DSR_submit.sh resume MODEL [SHARD]"; exit 1; }
    sh_tag="s${SHARD//\//of}"
    lab="${MODEL}-${sh_tag}"
    (( $(active "${lab}") == 0 )) || { echo "${lab} already queued or running"; exit 1; }
    resources "${MODEL}" main
    submit_one "${lab}" "${DSR_DATA_PART:-all}" "${MODEL}" "${SHARD}" "${T}" "${GPU_ARGS[@]}"
    ;;
  status)
    echo "=== DSR_ROOT=${DSR_ROOT}"
    squeue -u "${USER}" || true
    echo "=== jobs.txt (last 20)"
    tail -n 20 "${LOG}" 2>/dev/null || echo "(no jobs yet)"
    echo "=== COMPLETE markers"
    find "${DSR_ROOT}" -maxdepth 3 -name 'COMPLETE_*' 2>/dev/null | sort || true
    ;;
  *)
    echo "unknown command '${CMD}' (expected smoke | main | resume | status)"; exit 1
    ;;
esac
