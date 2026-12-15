#!/usr/bin/env bash
# MIT submission from the ICE login node (design note, section 9). The code directory is derived from this script's own
# location and must be the immutable per-tag execution directory /storage/ice1/2/1/gmat3/research/MIT/exec/<tag>, a
# clean checkout of an MIT freeze or deviation tag (made once with the commands in the design note, then read-only).
# Jobs never use a shared checkout, so re-tagging or checking out other code cannot change a queued job.
#   MIT_PLAN=minimal <exec>/pace/research/MIT_submit.sh smoke      # contrast-blind smoke of the plan's smoke models
#                                                                  # (one L40S job, <= 0:18) + readout and costing
#   MIT_PLAN=minimal <exec>/pace/research/MIT_submit.sh main       # one GPU job per pack with unfinished models
#   MIT_PLAN=minimal <exec>/pace/research/MIT_submit.sh resubmit   # the ONE resubmission (needs PENDING.json); final
#   MIT_PLAN=minimal <exec>/pace/research/MIT_submit.sh final      # analysis by hand if the job that would run it died
#   <exec>/pace/research/MIT_submit.sh status
# Optional: MIT_NO_SMOKE=1 (main: models on a smoke list may run unsmoked; logged),
# MIT_UNPACK=1 (main: one job per model instead of per pack, for a shorter wall time when the deadline is near).
# Every job: -A coc -q coc-ice -p ice-gpu, bracketed --constraint, --nice=0, --deadline=2026-12-16T21:00:00; logged in
# runs/jobs.txt. Reserve the plan's projected GPU-hours (runs/smoke/readout.json "cost", reserve_gpu_h) first.
# If the smoke job ends before its readout is written, run it by hand on the login node:
#   PYTHONPATH=<exec> /storage/ice1/2/1/gmat3/envs/serve2/bin/python -m wf.research.mit.smoke --root <runs> --cost
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
BASE=/storage/ice1/2/1/gmat3/research/MIT
ROOT="${BASE}/runs"
TAG="$(git -C "${CODE}" describe --exact-match --tags HEAD 2>/dev/null)" || { echo "HEAD carries no tag: refused"; exit 1; }
[[ "${TAG}" =~ ^research-paperA-mitigation-(frozen|deviation)- ]] || { echo "not an MIT tag (${TAG}): refused"; exit 1; }
[[ "${CODE}" == "${BASE}/exec/${TAG}" ]] || { echo "${CODE} is not the per-tag execution directory ${BASE}/exec/${TAG}: refused"; exit 1; }
[[ -z "$(git -C "${CODE}" status --porcelain)" ]] || { echo "execution directory not clean: refused"; exit 1; }
SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
PYV() { env -u WF_MOCK_SCORE PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1 "${SERVE2}" "$@"; }
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00 "--chdir=${ROOT}")

sub() {  # <plan> <models a:b> <stage> sbatch-args... -> job id; logs only a successful submission
  local plan="$1" models="$2" stage="$3" id
  shift 3
  # every variable is set in the environment (sbatch --export=ALL,VAR=a,b would cut a value at a comma)
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u WF_WEIGHTS -u WF_WEIGHTS_RECORD -u PYTHONPATH \
       -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       MIT_CODE="${CODE}" MIT_ROOT="${ROOT}" MIT_PLAN="${plan}" MIT_MODELS="${models}" MIT_STAGE="${stage}" \
       MIT_FINAL="${MIT_FINAL_SUB:-}" MIT_LIMIT_MIN="${MIT_LIMIT_SUB:-1440}" sbatch --parsable --export=ALL "${COMMON[@]}" \
       --output="${ROOT}/logs/MIT_${stage}_%j.out" --error="${ROOT}/logs/MIT_${stage}_%j.err" "$@" \
       "${CODE}/pace/research/MIT_gpu.sbatch") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git -C "${CODE}" rev-parse --short HEAD) plan=${plan} ${id} stage=${stage} models=${models} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

active_models() {  # models with an MIT job still queued or running
  [[ -f "${ROOT}/jobs.txt" ]] || return 0
  local q
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  awk '{for(i=1;i<=NF;i++){if($i ~ /^plan=/){id=$(i+1)}; if($i ~ /^models=/){sub("models=","",$i); print id, $i}}}' \
    "${ROOT}/jobs.txt" | while read -r id ms; do
      # D1: an if, so a job that is no longer queued does not end the loop with status 1 (under set -e and
      # pipefail that made busy=$(active_models) in main exit silently after the input check)
      if grep -qx "${id}" <<< "${q}"; then tr ':' '\n' <<< "${ms}"; fi
    done | sort -u
}

resources() {  # <plan> <pack a:b> -> sbatch resources: limit 1.5 x the pack's upper projection, --time-min its central
  # projection (Slurm may then start the job with a shorter limit that still ends before the deadline; the work is
  # resumable). One GPU type per model size, so a resumed practice run never meets LS's GPU-name check.
  PYV - "$1" "$2" "${ROOT}/smoke/readout.json" <<'PY'
import json, math, sys
from pathlib import Path
from wf.research.mit import smoke
from wf.research.ls.models import ROSTER
plan, pack, ro = sys.argv[1], sys.argv[2].split(":"), Path(sys.argv[3])
readout = json.loads(ro.read_text())["readout"] if ro.exists() else {}
per = smoke.project(readout)["plans"][plan]["per_model"]
hi = sum(per[m]["gpu_h_upper"] for m in pack)
lo = sum(per[m]["gpu_h_central"] for m in pack)
minutes = max(60, math.ceil(1.5 * hi * 60 / 15) * 15)
tmin = min(minutes, max(60, math.ceil(lo * 60 / 15) * 15))
big = any(ROSTER[m].gpu_min_gb >= 80 for m in pack)
mem = max(ROSTER[m].mem_gb for m in pack)
cons = "[gpu-h100]" if big else "[gpu-l40s]"
print(f"--gres=gpu:1 --constraint={cons} --mem={mem}G -t {minutes // 60}:{minutes % 60:02d}:00 "
      f"--time-min={tmin // 60}:{tmin % 60:02d}:00")
PY
}

limit_min() {  # the -t H:MM:00 of a resources line, in minutes (the job's latest end, for its running marker)
  local t
  t=$(grep -oE -- '-t [0-9]+:[0-9]{2}:00' <<< "$1" | awk '{print $2}')
  echo $(( 10#${t%%:*} * 60 + 10#$(cut -d: -f2 <<< "${t}") ))
}

todo_packs() {  # <plan> -> one line per pack: the pack's unfinished models joined by ':' (empty packs omitted)
  PYV - "${ROOT}" "$1" <<'PY'
import json, sys
from pathlib import Path
from wf.research.mit.frozen import PLANS
from wf.research.mit.analysis import model_state
root, plan = Path(sys.argv[1]), PLANS[sys.argv[2]]
for pack in plan["packs"]:
    left = [m for m in pack if any(model_state(root, p, m, n) == "unfinished"
                                   for p, n in zip(("ls", "sb"), plan["models"][m]))]
    if left:
        print(":".join(left))
PY
}

case "${1:?stage: smoke | main | resubmit | status}" in
  smoke)
    PLAN="${MIT_PLAN:?set MIT_PLAN}"
    ! grep -q " stage=smoke " <(grep "plan=${PLAN} " "${ROOT}/jobs.txt" 2>/dev/null) || { echo "smoke of ${PLAN} already submitted"; exit 1; }
    SM=$(PYV -c "from wf.research.mit.frozen import SMOKE_MODELS; print(':'.join(SMOKE_MODELS['${PLAN}']))")
    [[ -n "${SM}" ]] || { echo "plan ${PLAN} has no model to smoke"; exit 0; }
    PYV -m wf.research.mit.frozen --materialize "${ROOT}"
    MIT_LIMIT_SUB=18 sub "${PLAN}" "${SM}" smoke --gres=gpu:1 "--constraint=[gpu-l40s]" --mem=64G -t 0:18:00 ;;
  main)
    PLAN="${MIT_PLAN:?set MIT_PLAN}"
    [[ ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] || { echo "the analysis of ${PLAN} has run"; exit 1; }
    # review finding 13: main runs once per plan; afterwards only the one resubmission or the final analysis
    ! grep -qE "plan=${PLAN} [0-9]+ stage=main |RESUBMIT plan=${PLAN} " "${ROOT}/jobs.txt" 2>/dev/null \
      || { echo "main of ${PLAN} was already submitted: use resubmit (once) or final"; exit 1; }
    if [[ -z "${MIT_NO_SMOKE:-}" ]]; then
      PYV - "${ROOT}/smoke/readout.json" "${PLAN}" <<'PY' || { echo "smoke readout missing or not clean for this plan (MIT_NO_SMOKE=1 overrides, logged)"; exit 1; }
import json, sys
from wf.research.mit.frozen import PLAN_ORDER, SMOKE_MODELS
r = json.load(open(sys.argv[1]))["readout"]
need = [m for p in PLAN_ORDER[: PLAN_ORDER.index(sys.argv[2]) + 1] for m in SMOKE_MODELS[p]]
bad = [m for m in need if any(r.get(m, {}).get(q, {}).get("status") != "smoked"
                              or not r[m][q].get("prompt_checks_ok") for q in ("ls", "sb"))]
sys.exit(1 if bad else 0)
PY
    else
      echo "$(date '+%F %T') MIT_NO_SMOKE=1 plan=${PLAN}" >> "${ROOT}/jobs.txt"
    fi
    PYV -m wf.research.mit.frozen --materialize "${ROOT}"
    busy=$(active_models)
    ids=()
    while read -r pack; do
      [[ -n "${pack}" ]] || continue
      left=()
      for m in ${pack//:/ }; do grep -qx "${m}" <<< "${busy}" && echo "${m}: an MIT job is queued or running; skipped" || left+=("${m}"); done
      [[ ${#left[@]} -gt 0 ]] || continue
      p=$(IFS=:; echo "${left[*]}")
      r=$(resources "${PLAN}" "${p}")
      # shellcheck disable=SC2086
      id=$(MIT_LIMIT_SUB=$(limit_min "${r}") sub "${PLAN}" "${p}" main ${r}) || { echo "submission of ${p} failed; submitted so far: ${ids[*]:-none}"; exit 1; }
      ids+=("${id}")
    done < <(if [[ -n "${MIT_UNPACK:-}" ]]; then todo_packs "${PLAN}" | tr ':' '\n'; else todo_packs "${PLAN}"; fi)
    echo "${ids[*]:-nothing to submit}" ;;
  resubmit)
    PLAN="${MIT_PLAN:?set MIT_PLAN}"
    ! grep -q "RESUBMIT plan=${PLAN} " "${ROOT}/jobs.txt" 2>/dev/null || { echo "the one resubmission of ${PLAN} was made"; exit 1; }
    [[ -f "${ROOT}/analysis_${PLAN}/PENDING.json" && ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] \
      || { echo "no PENDING analysis of ${PLAN}: nothing to resubmit"; exit 1; }
    [[ -z "$(active_models)" ]] || { echo "MIT jobs still queued or running"; exit 1; }
    echo "$(date '+%F %T') RESUBMIT plan=${PLAN}" >> "${ROOT}/jobs.txt"
    ids=()
    while read -r pack; do
      [[ -n "${pack}" ]] || continue
      r=$(resources "${PLAN}" "${pack}")
      # shellcheck disable=SC2086
      id=$(MIT_FINAL_SUB=1 MIT_LIMIT_SUB=$(limit_min "${r}") sub "${PLAN}" "${pack}" main ${r}) || { echo "resubmission of ${pack} failed"; exit 1; }
      ids+=("${id}")
    done < <(todo_packs "${PLAN}")
    echo "${ids[*]:-nothing unfinished}" ;;
  final)  # the plan's analysis by hand on the login node (CPU, seconds), only when a job that would have run it was
          # killed: PENDING.json exists, no metrics, no MIT job queued or running; it is final (reports what is unfinished)
    PLAN="${MIT_PLAN:?set MIT_PLAN}"
    [[ -f "${ROOT}/analysis_${PLAN}/PENDING.json" && ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] || { echo "no PENDING analysis of ${PLAN}"; exit 1; }
    [[ -z "$(active_models)" ]] || { echo "MIT jobs still queued or running"; exit 1; }
    echo "$(date '+%F %T') FINAL-BY-HAND plan=${PLAN}" >> "${ROOT}/jobs.txt"
    PYV -m wf.research.mit.analysis --root "${ROOT}" --plan "${PLAN}" --force-final --ignore-markers \
      --ls-frozen /storage/ice1/2/1/gmat3/research/LS --pa-frozen /storage/ice1/2/1/gmat3/research/PA ;;
  status)
    for p in minimal preferred expanded; do echo "${p}: $(todo_packs "${p}" | tr '\n' ' ')"; done
    echo "active: $(active_models | tr '\n' ' ')" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
