#!/usr/bin/env bash
# MD submission from the ICE login node, run from the per-tag execution checkout (pattern of BG_submit.sh):
#   git clone --branch <tag> <repo or bundle> /storage/ice1/2/1/gmat3/research/MD/exec/<tag>
#   cd /storage/ice1/2/1/gmat3/research/MD/exec/<tag> && pace/research/MD_submit.sh <command>
# Commands:
#   smoke GROUP        the first two steps only (2 items per model, contrast-blind), limit 0:30; optional
#   main GROUP         gemma | pair1 (Qwen3-8B, Llama-3.1-8B) | pair2 (Mistral-7B, OLMo-2-7B) | q35 | q27:
#                      smoke items, start gate, practice gate and evaluation in one job, by rules fixed in the code
#   resume GROUP       continue a job that stopped early, on the same card type
#   analyse [GROUPS]   CPU; refuses while a listed model is unfinished (default: every group ever submitted)
#   analyse-final      the same, listing unfinished models as unfinished
#   status             job log, completion markers and gate files; no estimate
# Overrides for queue trouble: MD_PART, MD_CONSTRAINT, MD_TIME. Reserve the GPU-hours in the ledger first.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CODE}/pace/research/MD_env.sh"
LOG="${MD_BASE}/jobs.txt"
CMD="${1:?command}"; GROUP="${2:-}"
need_frozen() { [[ "${MD_TAG}" =~ ^research-MD-(design-frozen|deviation)- ]] || { echo "${MD_TAG}: ${CMD} needs a design-frozen or deviation tag"; exit 1; }; }
active() { squeue -h -u "${USER}" -o %j | grep -cx "PAS-MD-$1" || true; }
logged() { [[ -f "${LOG}" ]] && grep -qF " $1 job=" "${LOG}"; }
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
submit() {  # <label> <stage> <models> <time> <sbatch args...>
  local lab="$1" stage="$2" models="$3" t="$4" id
  shift 4
  "${PY}" -m wf.research.md.frozen --materialize "${MD_ROOT}/items"
  # variables go through the environment: sbatch --export would cut a value at a comma
  id=$(MD_CODE_HINT="${CODE}" MD_STAGE="${stage}" MD_MODELS="${models}" MD_LIMIT_S="$(secs "${t}")" MD_FINAL="${FINAL:-}" MD_MIN_MIB="${MIN_MIB:-0}" \
       sbatch --parsable --export=ALL -A coc -q coc-ice --nice=500 --deadline=2026-12-16T21:00:00 -t "${t}" \
       -J "PAS-MD-${lab}" "$@" "${CODE}/pace/research/MD_job.sbatch") || { echo "sbatch failed"; exit 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; exit 1; }
  echo "$(date '+%F %T') ${MD_TAG} $(git rev-parse --short HEAD) ${LABEL_LOG:-${lab}} job=${id} -t ${t} models=${models// /,} $*" | tee -a "${LOG}"
}
resources() {  # <group>: limit, memory, partition, constraint
  case "$1" in
    gemma)       T=3:00:00; MEM=128G; MIN_MIB=79000; CON="(A100-80GB|gpu-h100|gpu-h200)" ;;
    pair1|pair2) T=2:15:00; MEM=64G;  MIN_MIB=39000; CON="(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)" ;;
    q35)         T=2:45:00; MEM=96G;  MIN_MIB=39000; CON="(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)" ;;
    q27)         T=4:00:00; MEM=128G; MIN_MIB=79000; CON="(A100-80GB|gpu-h100|gpu-h200)" ;;
    *) echo "unknown group '$1' (gemma | pair1 | pair2 | q35 | q27)"; exit 1 ;;
  esac
  if [[ "${CMD}" == smoke ]]; then T=0:30:00; fi
  local used                      # a model stays on one card type: a resume asks for the card of its earlier scores
  used=$("${PY}" -c 'import glob, json, sys
g = {json.load(open(p))["gpu"] for m in sys.argv[2:] for p in glob.glob(f"{sys.argv[1]}/*/{m}/run_meta.json")}
k = lambda n: "gpu-l40s" if "L40S" in n else "A100-80GB" if "A100" in n and "80" in n else "gpu-a100" if "A100" in n else "gpu-h100" if "H100" in n else "gpu-h200"
print("|".join(sorted({k(n) for n in g})))' "${MD_ROOT}" $(md_group "$1"))
  [[ "${used}" != *"|"* ]] || { echo "models of $1 were scored on different cards (${used}): set MD_CONSTRAINT"; [[ -n "${MD_CONSTRAINT:-}" ]] || exit 1; }
  [[ -z "${used}" ]] || CON="(${used})"
  T="${MD_TIME:-${T}}"; CON="${MD_CONSTRAINT:-${CON}}"
  # coc-gpu has no H100 or H200: a job that can only use those must name ice-gpu alone
  if [[ "${CON}" =~ (l40s|[aA]100) ]]; then PART=ice-gpu,coc-gpu; else PART=ice-gpu; fi
  PART="${MD_PART:-${PART}}"
  GPU_ARGS=(-p "${PART}" --gres=gpu:1 "--mem=${MEM}" "--constraint=${CON}")
}
case "${CMD}" in
  smoke)
    resources "${GROUP}"
    (( $(active "${GROUP}") == 0 )) || { echo "a job of ${GROUP} is queued or running"; exit 1; }
    LABEL_LOG="${GROUP}-smoke" submit "${GROUP}" smoke "$(md_group "${GROUP}")" "${T}" "${GPU_ARGS[@]}" ;;
  main)
    need_frozen; resources "${GROUP}"
    ! logged "${GROUP}" || { echo "${GROUP}: main already submitted (use resume if it stopped early)"; exit 1; }
    (( $(active "${GROUP}") == 0 )) || { echo "a job of ${GROUP} is queued or running"; exit 1; }
    submit "${GROUP}" main "$(md_group "${GROUP}")" "${T}" "${GPU_ARGS[@]}" ;;
  resume)
    need_frozen; resources "${GROUP}"
    logged "${GROUP}" || { echo "${GROUP}: nothing to resume"; exit 1; }
    (( $(active "${GROUP}") == 0 )) || { echo "${GROUP}: still queued or running"; exit 1; }
    LABEL_LOG="${GROUP}-resume" submit "${GROUP}" main "$(md_group "${GROUP}")" "${T}" "${GPU_ARGS[@]}" ;;
  analyse|analyse-final)
    need_frozen
    [[ ! -e "${MD_ROOT}/analysis/metrics.json" ]] || { echo "the analysis has run"; exit 1; }
    [[ "${CMD}" == analyse-final ]] && FINAL=1
    shift; GS=("$@"); if (( ${#GS[@]} == 0 )); then for g in gemma pair1 pair2 q35 q27; do if logged "${g}"; then GS+=("${g}"); fi; done; fi
    (( ${#GS[@]} > 0 )) || { echo "no group has been submitted"; exit 1; }
    MS=""; for g in "${GS[@]}"; do MS="${MS} $(md_group "${g}")"; done
    submit analyse analyse "${MS# }" 1:00:00 -p ice-cpu --mem=8G ;;
  status)
    [[ -f "${LOG}" ]] && cat "${LOG}"
    ls "${MD_ROOT}"/*/*/DONE.json "${MD_ROOT}"/gates/*.json 2>/dev/null || true ;;
  *) echo "unknown command ${CMD}"; exit 1 ;;
esac
