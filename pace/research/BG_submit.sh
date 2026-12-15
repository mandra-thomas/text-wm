#!/usr/bin/env bash
# BG submission from the ICE login node, run from the per-tag execution checkout:
#   git clone --branch <tag> <repo or bundle> /storage/ice1/2/1/gmat3/research/BG/exec/<tag>
#   cd /storage/ice1/2/1/gmat3/research/BG/exec/<tag> && pace/research/BG_submit.sh <command>
# Commands (the smoke may run from a research-BG-smoke-* tag; main and analyse need a design-frozen or deviation tag):
#   smoke              the four shared-cache models, 2 items each, contrast-blind (limit 0:30)
#   main GROUP         anchors (four shared-cache models; needs a passing smoke readout, or BG_COMBINED=1)
#                      gemma (Gemma-4-31B, then Qwen3.5-9B) | q27 (Qwen3.8-27B): smoke, start gate, practice gate and
#                      evaluation in one job, by the fixed rules of wf/research/bg/smoke.py and calib.py
#   resume GROUP       continue a main job that stopped early; refused while a BG job of the group is queued or running
#   analyse            all models of all groups, CPU; writes nothing while a model is unfinished
#   analyse-final      the same, listing unfinished models as unfinished (runs once)
#   status             job log, completion markers and the smoke's pass flag; no estimate
# Overrides for queue trouble: BG_PART, BG_CONSTRAINT, BG_TIME. Reserve the GPU-hours in the ledger first.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CODE}/pace/research/BG_env.sh"
LOG="${BG_BASE}/jobs.txt"
CMD="${1:?command}"; GROUP="${2:-}"
need_frozen() { [[ "${BG_TAG}" =~ ^research-BG-(design-frozen|deviation)- ]] || { echo "${BG_TAG}: ${CMD} needs a design-frozen or deviation tag"; exit 1; }; }
active() { squeue -h -u "${USER}" -o %j | grep -cx "PAS-BG-$1" || true; }
logged() { [[ -f "${LOG}" ]] && grep -qF " $1 job=" "${LOG}"; }
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
submit() {  # <label> <stage> <models> <time> <sbatch args...>
  local lab="$1" stage="$2" models="$3" t="$4" id
  shift 4
  "${PY}" -m wf.research.bg.frozen --materialize "${BG_ROOT}/items"
  # variables go through the environment: sbatch --export would cut a value at a comma
  id=$(BG_CODE_HINT="${CODE}" BG_STAGE="${stage}" BG_MODELS="${models}" BG_LIMIT_S="$(secs "${t}")" BG_FINAL="${FINAL:-}" BG_MIN_MIB="${MIN_MIB:-0}" \
       sbatch --parsable --export=ALL -A coc -q coc-ice --nice=500 --deadline=2026-12-16T21:00:00 -t "${t}" \
       -J "PAS-BG-${lab}" "$@" "${CODE}/pace/research/BG_job.sbatch") || { echo "sbatch failed"; exit 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; exit 1; }
  echo "$(date '+%F %T') ${BG_TAG} $(git rev-parse --short HEAD) ${LABEL_LOG:-${lab}} job=${id} -t ${t} models=${models// /,} $*" | tee -a "${LOG}"
}
resources() {  # <group>: limit, memory, partition, constraint
  case "$1" in
    smoke)   T=0:30:00; MEM=64G;  MIN_MIB=44000; CON="(gpu-l40s|A100-80GB|gpu-h100|gpu-h200)" ;;
    anchors) T=2:30:00; MEM=64G;  MIN_MIB=44000; CON="(gpu-l40s|A100-80GB|gpu-h100|gpu-h200)" ;;
    gemma)   T=2:45:00; MEM=128G; MIN_MIB=79000; CON="(A100-80GB|gpu-h100|gpu-h200)" ;;
    q27)     T=2:30:00; MEM=128G; MIN_MIB=79000; CON="(A100-80GB|gpu-h100|gpu-h200)" ;;
    *) echo "unknown group '$1' (anchors | gemma | q27)"; exit 1 ;;
  esac
  T="${BG_TIME:-${T}}"; PART="${BG_PART:-ice-gpu,coc-gpu}"; CON="${BG_CONSTRAINT:-${CON}}"
  GPU_ARGS=(-p "${PART}" --gres=gpu:1 "--mem=${MEM}" "--constraint=${CON}")
}
case "${CMD}" in
  smoke)
    (( $(active smoke) == 0 )) || { echo "a smoke is queued or running"; exit 1; }
    resources smoke
    submit smoke smoke "$(bg_group anchors)" "${T}" "${GPU_ARGS[@]}" ;;
  main)
    need_frozen; resources "${GROUP}"
    ! logged "${GROUP}" || { echo "${GROUP}: main already submitted (use resume if it stopped early)"; exit 1; }
    [[ "${GROUP}" != anchors || -n "${BG_COMBINED:-}" ]] || "${PY}" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("smoke pass:", r["pass"]); sys.exit(0 if r["pass"] else 1)' \
      "${BG_ROOT}/gates/smoke_readout.json" || { echo "no passing smoke readout"; exit 1; }
    submit "${GROUP}" main "$(bg_group "${GROUP}")" "${T}" "${GPU_ARGS[@]}" ;;
  resume)
    need_frozen; resources "${GROUP}"
    logged "${GROUP}" || { echo "${GROUP}: nothing to resume"; exit 1; }
    (( $(active "${GROUP}") == 0 )) || { echo "${GROUP}: still queued or running"; exit 1; }
    LABEL_LOG="${GROUP}-resume" submit "${GROUP}" main "$(bg_group "${GROUP}")" "${T}" "${GPU_ARGS[@]}" ;;
  analyse|analyse-final)
    need_frozen
    [[ ! -e "${BG_ROOT}/analysis/metrics.json" ]] || { echo "the analysis has run"; exit 1; }
    [[ "${CMD}" == analyse-final ]] && FINAL=1
    submit analyse analyse "$(bg_group anchors) $(bg_group gemma) $(bg_group q27)" 1:00:00 -p ice-cpu --mem=8G ;;
  status)
    [[ -f "${LOG}" ]] && cat "${LOG}"
    ls "${BG_ROOT}"/*/*/DONE.json "${BG_ROOT}"/gates/*.json 2>/dev/null || true ;;
  *) echo "unknown command ${CMD}"; exit 1 ;;
esac
