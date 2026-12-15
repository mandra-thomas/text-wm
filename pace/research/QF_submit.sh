#!/usr/bin/env bash
# QF submission from the ICE login node, from the frozen checkout QF/exec/<tag> (QF_design.md, section 8).
#   fmt      SB-FMT practice gates, three models, one job (contrast-free; checks itself before scoring)
#   build    CPU: SB-X's fresh worlds and cue gate (independent of fmt)
#   sbx      SB-X; only after every format decision exists; nothing is submitted if no format was released. The time limit
#            comes from the practice run's measured rate, and the job stays on that run's GPU type
#   gemma    PA-SB on Gemma-4-31B, one self-gating job on a card of 80 GB or more
#   nann     NANN, four models, one self-gating job
#   resume STAGE   the same stage again, to finish a partial run (refused while a job of the stage is queued or running)
#   formats  no job: each format against PA-SB's own on the same practice worlds (seconds of CPU; after fmt)
#   status   job log, gate flags and markers (no estimate)
# QF_DRY=1 prints the sbatch command without submitting.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/QF_env.sh"
LOG="${QF_BASE}/jobs.txt"
SMALL='(gpu-l40s|gpu-h100|gpu-h200)'
BIG='(A100-80GB|gpu-h100|gpu-h200)'
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
active() { squeue -h -u "${USER}" -o %j | grep -cx "PAS-QF-$1" || true; }
sub() {  # <stage> <limit H:MM:SS> <models> <sbatch arguments ...>
  local st="$1" t="$2" ms="$3" id
  shift 3
  [[ "$(active "${st}")" == 0 ]] || { echo "${st}: a job is queued or running: refused"; return 1; }
  local cmd=(sbatch --parsable --export=ALL -A coc -q coc-ice --nice="${QF_NICE:-500}" --deadline=2026-12-16T21:00:00 -t "${t}"
             -J "PAS-QF-${st}" "$@" "${QF_CODE}/pace/research/QF_job.sbatch")
  export QF_CODE_HINT="${QF_CODE}" QF_STAGE="${st}" QF_MODELS="${ms}" QF_LIMIT_S="$(secs "${t}")"
  if [[ -n "${QF_DRY:-}" ]]; then echo "QF_STAGE=${QF_STAGE} QF_MODELS='${QF_MODELS}' QF_LIMIT_S=${QF_LIMIT_S} ${cmd[*]}"; return 0; fi
  id=$("${cmd[@]}") || { echo "${st}: sbatch failed"; return 1; }
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "${st}: unparsable job id ${id}"; return 1; }
  echo "$(date '+%F %T') ${QF_TAG} $(git rev-parse --short HEAD) ${st} ${id} -t ${t} models=${ms}" >> "${LOG}"
  echo "${st} ${id}"
}
partition_of() {  # <constraint>: coc-gpu has no H100 or H200, so a job that allows only those must ask for ice-gpu alone
  case "$1" in *l40s*|*A100*) echo ice-gpu,coc-gpu ;; *) echo ice-gpu ;; esac
}
on() { echo "-p $(partition_of "$1") --gres=gpu:1 --cpus-per-task=6 --constraint=$1"; }  # no job sets either by itself
same_type() {  # <run folder>: the constraint of the GPU type an earlier job of this run used, else the default $2
  local g
  # shellcheck disable=SC2086  # $1 is a pattern
  g=$(cat ${QF_RUNS}/$1/run_meta.json 2>/dev/null | grep -o '"gpu": "[^"]*"' | sort -u || true)
  case "${g}" in "") echo "$2" ;; *L40S*) echo '(gpu-l40s)' ;; *A100*) echo '(A100-80GB)' ;; *) echo '(gpu-h100|gpu-h200)' ;; esac
}
submit() {
  case "$1" in
    fmt) sub fmt 1:20:00 "olmo2-7b-instruct llama3.1-8b mistral-7b-v0.3" --mem=64G $(on '(gpu-h100|gpu-h200)') ;;  # D1: PA-SB scored these models there
    build) sub build 0:30:00 "" -p ice-cpu --cpus-per-task=16 --mem=32G ;;
    sbx)
      local h ms hrs g t
      h=$("${PY_SERVE2}" -m wf.research.qf.fmt hours --root x --fmt-root "${QF_RUNS}/sbfmt")
      echo "${h}"
      "${PY_SERVE2}" -c 'import json,sys; sys.exit(1 if json.loads(sys.argv[1])["undecided"] else 0)' "${h}" || { echo "a format decision is missing: refused"; return 1; }
      ms=$("${PY_SERVE2}" -c 'import json,sys; print(*json.loads(sys.argv[1])["models"])' "${h}")
      [[ -n "${ms}" ]] || { echo "no format was released for any model: nothing to submit (the analysis of SB-FMT is its gate files)"; return 0; }
      [[ -e "${QF_RUNS}/sbx/gates/cue_gate.json" ]] || { echo "no cue gate for the fresh worlds (run build): refused"; return 1; }
      t=$("${PY_SERVE2}" -c 'import json,sys; m=int(json.loads(sys.argv[1])["hours"]*60*1.2)+12; print(f"{m//60}:{m%60:02d}:00")' "${h}")
      g=$("${PY_SERVE2}" -c 'import json,sys; g=json.loads(sys.argv[1])["gpu"]; print("(gpu-l40s)" if g==["L40S"] else "(gpu-h100|gpu-h200)" if g==["H"] else "")' "${h}")
      [[ -n "${g}" ]] || { echo "practice ran on two GPU types: submit by hand per model"; return 1; }
      sub sbx "${t}" "${ms}" --mem=64G $(on "${g}") ;;
    gemma) sub gemma 3:30:00 gemma4-31b-it --mem=128G $(on "$(same_type 'gemma/*/gemma4-31b-it' "${BIG}")") ;;
    nann) sub nann 2:50:00 "qwen3-8b olmo2-7b mistral-7b-v0.3 llama3.1-8b" --mem=64G $(on "$(same_type 'nann/main/*' "${SMALL}")") ;;
    *) echo "unknown stage $1"; return 1 ;;
  esac
}
case "${1:?command}" in
  fmt|build|sbx|gemma|nann)
    ! grep -qE " $1 [0-9]+ " "${LOG}" 2>/dev/null || { echo "$1 was submitted before: use resume"; exit 1; }
    submit "$1" ;;
  formats) "${PY_SERVE2}" -m wf.research.qf.fmt formats --root x --fmt-root "${QF_RUNS}/sbfmt" --pa "${QF_PA}" ;;
  resume) submit "${2:?stage}" ;;
  status)
    cat "${LOG}" 2>/dev/null || true
    squeue -u "${USER}" -o '%i %j %T %M %l %R' | grep -E 'PAS-QF|JOBID' || true
    for f in "${QF_RUNS}"/*/gates/*.json; do
      [[ -e "${f}" ]] && "${PY_SERVE2}" -c 'import json,sys; g=json.load(open(sys.argv[1])); print(sys.argv[1], {k: g[k] for k in ("ok","pass","pass_s1","pass_s2","chosen","evaluate","released") if k in g})' "${f}"
    done
    find "${QF_RUNS}" -name DONE.json | sort ;;
  *) echo "unknown command $1"; exit 1 ;;
esac
