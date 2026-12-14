#!/usr/bin/env bash
# X34 v2 submission, from the ICE login node in the frozen checkout (${R2}/code), by the coordinator after approval.
# Modelled on pace/W2s2_submit.sh (research/W2s2). Every job: -A coc -q coc-ice, --nice=0, --deadline from the config,
# --kill-on-invalid-dep=yes (a failed upstream job cancels everything downstream instead of leaving it pending).
# Only successful submissions are logged, to ${R2}/jobs.txt, each with a key; a key already logged is never submitted
# again (X34V2_RESUBMIT=1 allows one more submission of a key only when no job of that key is queued or running).
#
#   pace/x34v2_submit.sh prep      build (3 CPU jobs, parallel) -> Gate B (CPU, afterany the builds; a pass per run) ->
#                                  tokenization check per run (CPU, afterok gate) -> smoke (GPU, afterok the gate and the
#                                  v2 tokenization check; writes the smoke gate, a pass per model)
#   pace/x34v2_submit.sh regate    gate -> tokchecks -> smoke again without rebuilding (after a gate that wrote nothing
#                                  or failed its shared block; a passing gate is never rewritten)
#   pace/x34v2_submit.sh smoke     the smoke alone (after a failed smoke submission or smoke)
#   pace/x34v2_submit.sh score     one GPU scoring job per model (X34V2_MODELS, default all four), runs X34V2_RUNS
#                                  (default SCORE_RUNS: v2core = R1+R2 on the core, v2ext = R2 on the rest of v2, and
#                                  v1's four runs), time limit X34V2_SCORE_TIME (required; from the costing helper),
#                                  then the readout (CPU, afterany every scoring job). Needs the smoke gate passed.
#   pace/x34v2_submit.sh robust    the secondary prompt-robustness runs (v2rob: the robustness subset of v2, R2, three
#                                  lines) under each variant in ROBUST_VARIANTS: tokcheck (CPU) -> one GPU job per model
#                                  and variant, each afterany that model's primary scoring jobs (if still queued or
#                                  running) -> readout of primary + robustness. Time limit X34V2_ROBUST_TIME (required).
#   pace/x34v2_submit.sh extra NAME PATH PLAN ANALYSIS
#                                  register an extra pinned items file (e.g. the τ uncertain class) and submit its
#                                  tokenization check; then `X34V2_RUNS=NAME X34V2_MODELS="..." ... score`.
#   pace/x34v2_submit.sh tokcheck RUN [VARIANT]
#                                  a tokenization check alone, e.g. for the robustness variant on existing runs.
#   pace/x34v2_submit.sh readout   the readout alone (CPU), e.g. after a resubmitted scoring job; X34V2_FINAL=1 reads
#                                  effects even if some planned scoring is incomplete (only after the last resubmission).
# Rule fixed before any data (review P6): every scoring job stopped by the time guard is resubmitted (X34V2_RESUBMIT=1,
# same runs and models) while the deadline allows, without reading anything but the status readout.
# Optional: X34V2_VARIANT (default primary) for the tokcheck and score stages; X34V2_PER_CLASS etc. (see config) only for
# prep. Reserve the GPU-hours in the ledger first.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "${HERE}/x34v2_config.sh"
cd "${HERE}/.."
TAG=$(git describe --tags --exact-match --match 'research-X34v2-design-frozen-*' HEAD 2>/dev/null) \
  || { echo "HEAD is not exactly a research-X34v2-design-frozen-* tag: refused"; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty checkout: refused"; exit 1; }
mkdir -p "${R2}/gates" logs
VARIANT="${X34V2_VARIANT:-primary}"
COMMON=(-A coc -q coc-ice --nice=0 "--deadline=${X34V2_DEADLINE}" --kill-on-invalid-dep=yes)
JOBS="${R2}/jobs.txt"

logged() { [[ -f "${JOBS}" ]] && grep -qF " key=$1 " "${JOBS}"; }
active_ids() {  # active_ids PATTERN: job ids logged under keys matching the fixed string PATTERN, still queued or running
  local ids q
  ids=$(grep -F " key=$1" "${JOBS}" 2>/dev/null | grep -oE ' id=[0-9]+' | cut -d= -f2 | sort -u)
  q=$(squeue -h -u "${USER}" -o %i) || { echo "squeue failed" >&2; return 1; }  # fail closed (review P1)
  comm -12 <(echo "${ids}") <(echo "${q}" | sort -u) | tr '\n' ' '
}
may_submit() {  # key -> 0 if this key may be submitted now
  local a
  if logged "$1"; then
    [[ "${X34V2_RESUBMIT:-0}" == 1 ]] || { echo "key $1 already submitted (see ${JOBS}); set X34V2_RESUBMIT=1 to resubmit" >&2; return 1; }
    a=$(active_ids "$1 ") || return 1
    [[ -z "${a// /}" ]] || { echo "key $1 still has jobs queued or running: ${a}" >&2; return 1; }
  fi
  if [[ "$1" == score:* ]]; then  # review P1: never two scoring jobs of one model and variant at once, whatever the runs
    local mv="${1%:*}"
    a=$(active_ids "${mv}:") || return 1
    [[ -z "${a// /}" ]] || { echo "${mv}: a scoring job of this model is queued or running: ${a}" >&2; return 1; }
  fi
  return 0
}
sub() {  # sub KEY [VAR=VAL ...] -- sbatch args... ; prints the job id; logs only a successful submission
  local key="$1" id; shift
  local envs=()
  while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  envs+=("X34V2_EXPECT_COMMIT=$(git rev-parse HEAD)")  # review P13
  id=$(env "${envs[@]}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) key=${key} id=${id} env=[${envs[*]}] sbatch ${COMMON[*]} $*" >> "${JOBS}"
  echo "${id}"
}
cancel_all() { [[ $# -gt 0 ]] && scancel "$@" && echo "cancelled: $*" >&2; }

prep() {
  for k in build_v2 build_t1d build_t1c; do may_submit "prep:${k}" || exit 1; done
  [[ -x "${MINIGRID_ENV}/bin/python" ]] || { echo "${MINIGRID_ENV} missing: run pace/x34v2_install_cpu_env.sh first"; exit 1; }
  local ids=() b1 b2 b3
  local cfg=("X34V2_PER_CLASS=${PER_CLASS}" "X34V2_PER_CLASS_SETTLED=${PER_CLASS_SETTLED}" "X34V2_T1D_PAIRS_PER_LEVEL=${T1D_PAIRS_PER_LEVEL}" "X34V2_T1C_SETS_PER_LEVEL=${T1C_SETS_PER_LEVEL}")
  b1=$(sub prep:build_v2 "${cfg[@]}" X34V2_MODE=build_v2 -- -p ice-cpu -t 3:00:00 --job-name=X34v2-build-v2 pace/x34v2_cpu.sbatch) || { echo "submission failed"; exit 1; }; ids+=("$b1")
  b2=$(sub prep:build_t1d "${cfg[@]}" X34V2_MODE=build_t1d -- -p ice-cpu -t 3:00:00 --job-name=X34v2-build-t1d pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$b2")
  b3=$(sub prep:build_t1c "${cfg[@]}" X34V2_MODE=build_t1c -- -p ice-cpu -t 4:00:00 --job-name=X34v2-build-t1c pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$b3")
  # review P2: the gate runs after every build ends, whatever its outcome, and reads each run separately; a failed T1
  # build fails only that run
  after_builds "afterany:${b1}:${b2}:${b3}" "${ids[@]}"
}

after_builds() {  # after_builds DEPENDENCY [ids to cancel on failure]: gate -> tokcheck per run -> smoke
  local dep="$1"; shift
  local ids=("$@") g s t toks=()
  for k in gate smoke; do may_submit "prep:${k}" || { cancel_all "${ids[@]}"; exit 1; }; done
  local cfg=("X34V2_PER_CLASS=${PER_CLASS}" "X34V2_PER_CLASS_SETTLED=${PER_CLASS_SETTLED}" "X34V2_T1D_PAIRS_PER_LEVEL=${T1D_PAIRS_PER_LEVEL}" "X34V2_T1C_SETS_PER_LEVEL=${T1C_SETS_PER_LEVEL}")
  local depargs=(); [[ -n "${dep}" ]] && depargs=("--dependency=${dep}")
  g=$(sub prep:gate "${cfg[@]}" X34V2_MODE=gate -- -p ice-cpu -t 1:00:00 --job-name=X34v2-gate ${depargs[@]+"${depargs[@]}"} \
      pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$g")
  for r in ${BUILD_RUNS}; do  # v2 first: the smoke depends on toks[0]
    may_submit "tokcheck:${r}:${VARIANT}" || { cancel_all "${ids[@]}"; exit 1; }
    t=$(sub "tokcheck:${r}:${VARIANT}" X34V2_MODE=tokcheck "X34V2_RUN=${r}" "X34V2_VARIANT=${VARIANT}" -- -p ice-cpu -t 4:00:00 \
        --job-name="X34v2-tok-${r}" --dependency=afterok:"$g" pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
    ids+=("$t"); toks+=("$t")
  done
  # review P2: the smoke waits for the gate and the v2 tokenization check only; v1's runs gate their own scoring
  s=$(sub prep:smoke -- -p ice-gpu -t 0:50:00 "--constraint=${GPU_CONSTRAINT}" --job-name=X34v2-smoke \
      --dependency=afterok:"${g}:${toks[0]}" pace/x34v2_smoke.sbatch) \
    || { echo "smoke submission failed; CPU chain kept (${ids[*]}); resubmit the smoke with: $0 smoke"; exit 1; }
  echo "submitted: ${ids[*]}; gate ${g}; tokcheck ${toks[*]}; smoke ${s}"
}

to_s() {  # [D-]H:MM:SS -> seconds
  local d=0 t="$1" h m s
  if [[ "${t}" == *-* ]]; then d="${t%%-*}"; t="${t#*-}"; fi
  IFS=: read -r h m s <<< "${t}"
  [[ "${d}" =~ ^[0-9]+$ && "${h}" =~ ^[0-9]+$ && "${m}" =~ ^[0-9]+$ && "${s}" =~ ^[0-9]+$ ]] || { echo "bad time ${1}" >&2; return 1; }
  echo $(( 10#${d} * 86400 + 10#${h} * 3600 + 10#${m} * 60 + 10#${s} ))
}

smoke() {  # resubmit the smoke alone (after a failed smoke submission or a failed smoke)
  may_submit prep:smoke || exit 1
  local s; s=$(sub prep:smoke -- -p ice-gpu -t 0:50:00 "--constraint=${GPU_CONSTRAINT}" --job-name=X34v2-smoke \
               pace/x34v2_smoke.sbatch) || { echo "submission failed"; exit 1; }
  echo "smoke ${s}"
}

score() {  # the primary runs, one GPU job per smoke-passing model, then the readout (afterany)
  local limit="${X34V2_SCORE_TIME:?set X34V2_SCORE_TIME=[D-]H:MM:SS from the costing helper}"
  submit_scoring "${X34V2_RUNS:-${SCORE_RUNS}}" "${VARIANT}" "${limit}" ""
}

robust() {  # the robustness runs (v2rob under each variant): tokcheck (CPU) -> one GPU job per model and variant, each
  # after that model's primary scoring jobs end (afterany) -> readout of primary + robustness (afterany)
  local limit="${X34V2_ROBUST_TIME:?set X34V2_ROBUST_TIME=[D-]H:MM:SS from the costing helper}"
  local v t ids_all=()
  for v in ${ROBUST_VARIANTS}; do
    # the same test as the job script: pass, for the build gate's v2 file, at this commit (wiring review W4)
    if ! python3 -c 'import json,sys; g=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); sys.exit(0 if g["pass"] is True and g["items_sha256"] == b["files"]["v2"]["sha256"] and g.get("commit") == sys.argv[3] else 1)' \
         "${R2}/gates/tokcheck/${ROBUST_RUN}__${v}.json" "${R2}/gates/build_gate.json" "$(git rev-parse HEAD)" 2>/dev/null; then
      may_submit "tokcheck:${ROBUST_RUN}:${v}" || exit 1
      t=$(sub "tokcheck:${ROBUST_RUN}:${v}" X34V2_MODE=tokcheck "X34V2_RUN=${ROBUST_RUN}" "X34V2_VARIANT=${v}" -- -p ice-cpu \
          -t 2:00:00 --job-name="X34v2-tok-${ROBUST_RUN}-${v}" pace/x34v2_cpu.sbatch) || { echo "submission failed"; exit 1; }
      echo "tokcheck ${ROBUST_RUN}/${v}: ${t} (scoring waits for it)"
    else
      t=""
    fi
    [[ ${#ids_all[@]} -eq 0 ]] || echo "already queued for robustness (no readout yet if the next step fails): ${ids_all[*]}"
    SUBMIT_NO_READOUT=1 submit_scoring "${ROBUST_RUN}" "${v}" "${limit}" "${t}"
    ids_all+=(${LAST_IDS})
  done
  local dep; dep=$(IFS=:; echo "${ids_all[*]}")
  local o; o=$(sub "readout:$(date +%s)" X34V2_MODE=readout "X34V2_RUNS=${SCORE_RUNS} ${ROBUST_RUN}" -- -p ice-cpu \
              -t "${READOUT_TIME}" --job-name=X34v2-readout --dependency=afterany:"${dep}" pace/x34v2_cpu.sbatch) \
    || { echo "readout submission failed; robustness jobs ${ids_all[*]} stay"; exit 1; }
  echo "robustness submitted: ${ids_all[*]}; readout ${o}"
}

submit_scoring() {  # submit_scoring RUNS VARIANT LIMIT TOKJOB
  local runs="$1" variant="$2" limit="$3" tokjob="$4"
  local limit_s tmin_s; limit_s=$(to_s "${limit}") || exit 1; tmin_s=$(to_s "${SCORE_TIME_MIN}") || exit 1
  local dl; dl=$(( $(date -d "${X34V2_DEADLINE}" +%s) - READOUT_RESERVE_S ))
  (( $(date +%s) + tmin_s <= dl )) || { echo "not even ${SCORE_TIME_MIN} of scoring fits before the deadline minus the readout reserve: refused"; exit 1; }
  local models="" pins="" r p mdl
  for mdl in ${X34V2_MODELS:-${X34V2_MODELS_ALL}}; do  # review P2: only models whose own smoke entry passed
    if python3 - "${R2}" "${mdl}" <<'PY'
import json, sys
g = json.load(open(sys.argv[1] + "/gates/smoke_gate.json"))
sys.exit(0 if g["models"].get(sys.argv[2], {}).get("pass") is True else 1)
PY
    then models="${models} ${mdl}"; else echo "model ${mdl}: smoke gate missing or not passed: not submitted"; fi
  done
  [[ -n "${models// /}" ]] || { echo "no model passed the smoke: nothing submitted"; exit 1; }
  for r in ${runs}; do
    # the pin is the base file's SHA from the build gate; the tokcheck must have passed unless it is the job this
    # submission waits for (robustness variants)
    p=$(python3 - "${R2}" "${r}" "${variant}" "${tokjob}" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from wf.research.x34v2.score import DERIVED, base_run
root, r, variant, tokjob = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
b = base_run(r)
assert not any(d["base"] == r for d in DERIVED.values()), f"{r} is scored only through its derived runs (wiring review W1)"
if r in DERIVED:
    assert variant in DERIVED[r]["variants"], f"{r} is not scored under {variant}"
g = json.loads((root / "gates/build_gate.json").read_text())
assert g["pass"] is True, "build gate (shared block)"
f = g["files"].get(b) or json.loads((root / f"gates/extra_{b}.json").read_text())
assert f.get("pass", True) is True, "build gate (this run)"
if not tokjob:
    tok = DERIVED[r]["tok"] if r in DERIVED else r
    t = json.loads((root / f"gates/tokcheck/{tok}__{variant}.json").read_text())
    assert t["pass"] is True and t["items_sha256"] == f["sha256"], "tokcheck"
print(f["sha256"])
PY
) || { echo "run ${r}: build gate, registration or tokenization check not passed: refused"; exit 1; }
    pins="${pins}${r}=${p};"
  done
  local ids=() rid
  for mdl in ${models}; do
    local key="score:${variant}:${mdl}:${runs// /,}"
    may_submit "${key}" || { cancel_all "${ids[@]}"; exit 1; }
    local deps=()
    [[ -n "${tokjob}" ]] && deps+=("afterok:${tokjob}")
    if [[ "${variant}" != primary ]]; then  # robustness after this model's primary scoring jobs end
      local prim; prim=$(active_ids "score:primary:${mdl}:") || { cancel_all "${ids[@]}"; exit 1; }
      for x in ${prim}; do deps+=("afterany:${x}"); done
    fi
    local depargs=(); [[ ${#deps[@]} -gt 0 ]] && depargs=("--dependency=$(IFS=,; echo "${deps[*]}")")
    rid=$(sub "${key}" "X34V2_MODEL=${mdl}" "X34V2_RUNS=${runs}" "X34V2_PINS=${pins}" "X34V2_VARIANT=${variant}" \
          "X34V2_LIMIT_S=${limit_s}" -- -p ice-gpu -t "${limit}" "--time-min=${SCORE_TIME_MIN}" "--constraint=${GPU_CONSTRAINT}" \
          --job-name="X34v2-${mdl}-${variant}" ${depargs[@]+"${depargs[@]}"} pace/x34v2_score.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
    ids+=("${rid}")
  done
  LAST_IDS="${ids[*]}"
  [[ "${SUBMIT_NO_READOUT:-0}" == 1 ]] && { echo "scoring submitted (${variant}): ${ids[*]}"; return 0; }
  local dep; dep=$(IFS=:; echo "${ids[*]}")
  local o; o=$(sub "readout:$(date +%s)" X34V2_MODE=readout "X34V2_RUNS=${runs}" -- -p ice-cpu -t "${READOUT_TIME}" \
              --job-name=X34v2-readout --dependency=afterany:"${dep}" pace/x34v2_cpu.sbatch) \
    || { echo "readout submission failed; scoring jobs ${ids[*]} stay"; exit 1; }
  echo "score submitted: ${ids[*]}; readout ${o}"
}

extra() {
  local name="${2:?name}" path="${3:?path}" plan="${4:?plan}" kind="${5:?analysis kind}"
  [[ "${name}" =~ ^[a-z0-9_]+$ ]] || { echo "name must be [a-z0-9_]+"; exit 1; }
  [[ " ${BUILD_RUNS} ${SCORE_RUNS} ${ROBUST_RUN} dry practice " != *" ${name} "* ]] || { echo "${name} is a built run's name: refused (review P14)"; exit 1; }
  local reg="${R2}/gates/extra_${name}.json"
  [[ ! -e "${reg}" ]] || { echo "${reg} exists: a registration is written once"; exit 1; }
  local sha; sha=$(sha256sum "${path}" | cut -d' ' -f1)
  python3 - "${reg}" "${name}" "${path}" "${sha}" "${plan}" "${kind}" "${TAG}" <<'PY'
import json, os, sys
reg, name, path, sha, plan, kind, tag = sys.argv[1:]
tmp = reg + ".tmp"
open(tmp, "w").write(json.dumps({"run": name, "path": path, "sha256": sha, "plan": plan, "analysis": kind,
                                 "registered_at_tag": tag}, indent=1) + "\n")
os.replace(tmp, reg)
PY
  may_submit "tokcheck:${name}:${VARIANT}" || exit 1
  local t; t=$(sub "tokcheck:${name}:${VARIANT}" X34V2_MODE=tokcheck "X34V2_RUN=${name}" "X34V2_VARIANT=${VARIANT}" -- \
              -p ice-cpu -t 4:00:00 --job-name="X34v2-tok-${name}" pace/x34v2_cpu.sbatch) || { echo "submission failed"; exit 1; }
  echo "registered ${name} sha256=${sha}; tokcheck ${t}"
}

tokcheck() {
  local r="${2:?run}" v="${3:-${VARIANT}}"
  may_submit "tokcheck:${r}:${v}" || exit 1
  local t; t=$(sub "tokcheck:${r}:${v}" X34V2_MODE=tokcheck "X34V2_RUN=${r}" "X34V2_VARIANT=${v}" -- -p ice-cpu -t 4:00:00 \
              --job-name="X34v2-tok-${r}" pace/x34v2_cpu.sbatch) || { echo "submission failed"; exit 1; }
  echo "tokcheck ${r}/${v}: ${t}"
}

case "${1:?stage: prep | regate | smoke | score | robust | extra | tokcheck | readout}" in
  prep) prep ;;
  regate) X34V2_RESUBMIT=1 after_builds "" ;;   # after a gate job that wrote no gate (exit 2) or a failed shared block
  smoke) smoke ;;
  score) score ;;
  robust) robust ;;
  extra) extra "$@" ;;
  tokcheck) tokcheck "$@" ;;
  readout) o=$(sub "readout:$(date +%s)" X34V2_MODE=readout "X34V2_FINAL=${X34V2_FINAL:-0}" "X34V2_RUNS=${X34V2_RUNS:-${SCORE_RUNS}}" -- \
               -p ice-cpu -t "${READOUT_TIME}" --job-name=X34v2-readout pace/x34v2_cpu.sbatch) && echo "${o}" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
