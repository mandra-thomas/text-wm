#!/usr/bin/env bash
# Follow-up studies (notes/research/followups_conditional_2026-12-14.md), submitted by the coordinator from the ICE
# login node. The helper runs from an immutable per-tag execution checkout and derives the code directory from its
# own location:
#   git clone --branch research-FU-design-frozen-<date> <repo> /storage/ice1/2/1/gmat3/research/FU/exec/research-FU-design-frozen-<date>
#   cd /storage/ice1/2/1/gmat3/research/FU/exec/<tag> && pace/research/FU_submit.sh <command>
# Commands:
#   smoke [STUDY ...]        one contrast-blind smoke job per study (default: all three), 0:30 each
#   smoke-retry STUDY        the one allowed resubmission of a failed smoke (before any main)
#   main STUDY               one GPU job for the study's models in sequence (FU_MODELS overrides the default list)
#   resume STUDY             the one allowed resubmission of a main job that ended partial (time limit or failure);
#                            refused while any FU job of the study is queued or running
#   analyse STUDY            the analysis alone (0:30), once, when a main job ended nonzero for an engineering
#                            reason after the other models finished (the analysis reports the unfinished model)
#   status                   the job log and the gate files' pass flags (no estimate is printed)
# Every job: -A coc -q coc-ice -p ice-gpu, a bracketed GPU constraint, --nice=0, --deadline=2026-12-16T21:00:00.
# The tag is the execution directory's name, and HEAD must carry it (git tag --points-at).
# Reserve GPU hours in the ledger first (design note, section 5.6): smoke 3 x 0.5 at most; main sbmech 3.5, lsmech 1.5,
# nreg 2.0 (time limits; the expected use is lower).
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CODE}/pace/research/FU_env.sh"
LOG="${FU_BASE}/jobs.txt"
COMMON=(-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00 --gres=gpu:1 --cpus-per-task=6 --mem=64G)
constraint_of() {  # the GPU types the followed study allows (LS's roster pins the L40S; PA-SB and natcons allow more)
  case "$1" in lsmech) echo "[gpu-l40s]" ;; *) echo "[gpu-l40s|gpu-a100|gpu-h100|gpu-h200]" ;; esac
}
limit_of() {  # <study> <stage> -> HH:MM:SS
  case "$1:$2" in *:smoke|*:analyse) echo 0:30:00 ;; sbmech:main) echo 3:30:00 ;; lsmech:main) echo 1:30:00 ;;
    nreg:main) echo 2:00:00 ;; *) return 2 ;; esac
}
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
active() { squeue -h -u "${USER}" -o %j | grep -c "^FU-$1-" || true; }
already() { [[ -f "${LOG}" ]] && grep -qE " $1 $2 [0-9]+ " "${LOG}"; }
sub() {  # <study> <stage> <log label> [extra sbatch args]
  local st="$1" sg="$2" lab="$3" t id
  shift 3
  t=$(limit_of "${st}" "${sg}")
  id=$(FU_CODE_HINT="${CODE}" FU_STUDY="${st}" FU_STAGE="${sg}" FU_LIMIT_S="$(secs "${t}")" FU_MODELS="${FU_MODELS:-}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" --constraint="$(constraint_of "${st}")" -t "${t}" -J "FU-${st}-${sg}" "$@" "${CODE}/pace/research/FU_job.sbatch") \
       || { echo "sbatch failed for ${st} ${sg}"; return 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; return 1; }
  echo "$(date '+%F %T') ${FU_TAG} $(git -C "${CODE}" rev-parse --short HEAD) ${st} ${lab} ${id} -t ${t} models=${FU_MODELS:-default}" >> "${LOG}"
  echo "${st} ${sg} ${id}"
}
valid() { case "$1" in sbmech|lsmech|nreg) ;; *) echo "unknown study $1"; exit 1 ;; esac; }
case "${1:?command}" in
  smoke)
    shift
    studies=("$@"); (( ${#studies[@]} )) || studies=(sbmech lsmech nreg)
    for s in "${studies[@]}"; do
      valid "${s}"
      if already "${s}" smoke; then echo "${s}: smoke already submitted (smoke-retry once if it failed)"; continue; fi
      sub "${s}" smoke smoke
    done ;;
  smoke-retry)
    s="${2:?study}"; valid "${s}"
    already "${s}" smoke || { echo "${s}: no smoke to retry"; exit 1; }
    already "${s}" smoke-retry && { echo "${s}: the one smoke retry was used"; exit 1; }
    already "${s}" main && { echo "${s}: main already submitted"; exit 1; }
    (( $(active "${s}") == 0 )) || { echo "${s}: a job is still queued or running"; exit 1; }
    rm -f "${FU_RUNS}/${s}/gates/smoke_readout.json"
    sub "${s}" smoke smoke-retry ;;
  main)
    s="${2:?study}"; valid "${s}"
    already "${s}" main && { echo "${s}: main already submitted (use resume once if it ended partial)"; exit 1; }
    already "${s}" smoke || { echo "${s}: no smoke submitted; run smoke first and commit its readout"; exit 1; }
    [[ -s "${FU_RUNS}/${s}/gates/smoke_readout.json" ]] || { echo "${s}: no smoke readout yet"; exit 1; }
    "${PY_SERVE2}" -c 'import json,sys; r=json.load(open(sys.argv[1])); bad=[m for m,v in r.items() if not (v.get("done") and v.get("all_finite"))]; print("smoke readout:", "ok" if not bad else bad); sys.exit(1 if bad else 0)' \
      "${FU_RUNS}/${s}/gates/smoke_readout.json" || { echo "${s}: smoke incomplete or non-finite for a model; not submitting main"; exit 1; }
    sub "${s}" main main ;;
  resume)
    s="${2:?study}"; valid "${s}"
    already "${s}" main || { echo "${s}: nothing to resume"; exit 1; }
    already "${s}" resume && { echo "${s}: the one resubmission was used"; exit 1; }
    (( $(active "${s}") == 0 )) || { echo "${s}: a job is still queued or running"; exit 1; }
    [[ ! -e "${FU_RUNS}/${s}/analysis/metrics.json" ]] || { echo "${s}: analysis exists; nothing to resume"; exit 1; }
    sub "${s}" main resume ;;
  analyse)
    s="${2:?study}"; valid "${s}"
    already "${s}" main || { echo "${s}: no main job submitted"; exit 1; }
    already "${s}" analyse && { echo "${s}: analysis already submitted"; exit 1; }
    (( $(active "${s}") == 0 )) || { echo "${s}: a job is still queued or running"; exit 1; }
    [[ ! -e "${FU_RUNS}/${s}/analysis/metrics.json" ]] || { echo "${s}: analysis exists (it runs once)"; exit 1; }
    sub "${s}" analyse analyse ;;
  status)
    [[ -f "${LOG}" ]] && cat "${LOG}"
    for f in "${FU_RUNS}"/*/gates/*.json; do
      [[ -e "${f}" ]] || continue
      "${PY_SERVE2}" -c 'import json,sys; g=json.load(open(sys.argv[1])); print(sys.argv[1], {k: g[k] for k in ("evaluate","registration_readable","readout") if k in g})' "${f}"
    done ;;
  *) echo "unknown command $1"; exit 1 ;;
esac
