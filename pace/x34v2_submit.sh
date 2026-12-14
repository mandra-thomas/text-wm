#!/usr/bin/env bash
# X34 v2 submission, from the ICE login node in the frozen checkout (${R2}/code), by the coordinator after approval.
# Modelled on pace/W2s2_submit.sh (research/W2s2). Every job: -A coc -q coc-ice, --nice=0, --deadline from the config,
# --kill-on-invalid-dep=yes (a failed upstream job cancels everything downstream instead of leaving it pending).
# Only successful submissions are logged, to ${R2}/jobs.txt, each with a key; a key already logged is never submitted
# again (X34V2_RESUBMIT=1 allows one more submission of a key only when no job of that key is queued or running).
#
#   pace/x34v2_submit.sh prep      build (3 CPU jobs, parallel) -> Gate B (CPU, afterok) -> tokenization check per run
#                                  (CPU, afterok gate) -> smoke (GPU, afterok every tokcheck; writes the smoke gate)
#   pace/x34v2_submit.sh score     one GPU scoring job per model (X34V2_MODELS, default all four), runs X34V2_RUNS
#                                  (default all five), time limit X34V2_SCORE_TIME (required; from the costing helper),
#                                  then the readout (CPU, afterany every scoring job). Needs the smoke gate passed.
#   pace/x34v2_submit.sh extra NAME PATH PLAN ANALYSIS
#                                  register an extra pinned items file (e.g. the τ uncertain class) and submit its
#                                  tokenization check; then `X34V2_RUNS=NAME X34V2_MODELS="..." ... score`.
#   pace/x34v2_submit.sh readout   the readout alone (CPU), e.g. after a resubmitted scoring job.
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
active_key() {  # job ids of key $1 still queued or running
  local ids q
  ids=$(grep -F " key=$1 " "${JOBS}" 2>/dev/null | grep -oE ' id=[0-9]+' | cut -d= -f2 | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}
may_submit() {  # key -> 0 if this key may be submitted now
  if logged "$1"; then
    [[ "${X34V2_RESUBMIT:-0}" == 1 ]] || { echo "key $1 already submitted (see ${JOBS}); set X34V2_RESUBMIT=1 to resubmit" >&2; return 1; }
    local a; a=$(active_key "$1"); [[ -z "${a// /}" ]] || { echo "key $1 still has jobs queued or running: ${a}" >&2; return 1; }
  fi
  return 0
}
sub() {  # sub KEY [VAR=VAL ...] -- sbatch args... ; prints the job id; logs only a successful submission
  local key="$1" id; shift
  local envs=()
  while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  id=$(env "${envs[@]}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) key=${key} id=${id} env=[${envs[*]}] sbatch ${COMMON[*]} $*" >> "${JOBS}"
  echo "${id}"
}
cancel_all() { [[ $# -gt 0 ]] && scancel "$@" && echo "cancelled: $*" >&2; }

prep() {
  for k in build_v2 build_t1d build_t1c gate smoke; do may_submit "prep:${k}" || exit 1; done
  [[ -x "${MINIGRID_ENV}/bin/python" ]] || { echo "${MINIGRID_ENV} missing: run pace/x34v2_install_cpu_env.sh first"; exit 1; }
  local ids=() b1 b2 b3 g s t toks=()
  local cfg=("X34V2_PER_CLASS=${PER_CLASS}" "X34V2_T1D_PAIRS_PER_LEVEL=${T1D_PAIRS_PER_LEVEL}" "X34V2_T1C_SETS_PER_LEVEL=${T1C_SETS_PER_LEVEL}")
  b1=$(sub prep:build_v2 "${cfg[@]}" X34V2_MODE=build_v2 -- -p ice-cpu -t 3:00:00 --job-name=X34v2-build-v2 pace/x34v2_cpu.sbatch) || { echo "submission failed"; exit 1; }; ids+=("$b1")
  b2=$(sub prep:build_t1d "${cfg[@]}" X34V2_MODE=build_t1d -- -p ice-cpu -t 3:00:00 --job-name=X34v2-build-t1d pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$b2")
  b3=$(sub prep:build_t1c "${cfg[@]}" X34V2_MODE=build_t1c -- -p ice-cpu -t 4:00:00 --job-name=X34v2-build-t1c pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$b3")
  g=$(sub prep:gate "${cfg[@]}" X34V2_MODE=gate -- -p ice-cpu -t 1:00:00 --job-name=X34v2-gate --dependency=afterok:"$b1:$b2:$b3" pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }; ids+=("$g")
  for r in ${RUNS_ALL}; do
    may_submit "tokcheck:${r}:${VARIANT}" || { cancel_all "${ids[@]}"; exit 1; }
    t=$(sub "tokcheck:${r}:${VARIANT}" X34V2_MODE=tokcheck "X34V2_RUN=${r}" "X34V2_VARIANT=${VARIANT}" -- -p ice-cpu -t 4:00:00 \
        --job-name="X34v2-tok-${r}" --dependency=afterok:"$g" pace/x34v2_cpu.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
    ids+=("$t"); toks+=("$t")
  done
  local dep; dep=$(IFS=:; echo "${toks[*]}")
  s=$(sub prep:smoke -- -p ice-gpu -t 0:50:00 "--constraint=${GPU_CONSTRAINT}" --job-name=X34v2-smoke \
      --dependency=afterok:"${dep}" pace/x34v2_smoke.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
  echo "prep submitted: build ${b1} ${b2} ${b3}; gate ${g}; tokcheck ${toks[*]}; smoke ${s}"
}

score() {
  local limit="${X34V2_SCORE_TIME:?set X34V2_SCORE_TIME=H:MM:SS from the costing helper}"
  python3 - "${R2}" <<'PY' || { echo "smoke gate missing or not passed: refused"; exit 1; }
import json, sys
assert json.load(open(sys.argv[1] + "/gates/smoke_gate.json"))["pass"] is True
PY
  local runs="${X34V2_RUNS:-${RUNS_ALL}}" models="${X34V2_MODELS:-${X34V2_MODELS_ALL}}" pins="" r p
  for r in ${runs}; do
    p=$(python3 - "${R2}" "${r}" "${VARIANT}" <<'PY'
import json, sys
from pathlib import Path
root, r = Path(sys.argv[1]), sys.argv[2]
g = json.loads((root / "gates/build_gate.json").read_text())
assert g["pass"] is True, "build gate"
f = g["files"].get(r) or json.loads((root / f"gates/extra_{r}.json").read_text())
t = json.loads((root / f"gates/tokcheck/{r}__{sys.argv[3]}.json").read_text())
assert t["pass"] is True and t["items_sha256"] == f["sha256"], "tokcheck"
print(f["sha256"])
PY
) || { echo "run ${r}: build gate, registration or tokenization check not passed: refused"; exit 1; }
    pins="${pins}${r}=${p};"
  done
  local h m s ids=() rid
  IFS=: read -r h m s <<< "${limit}"
  local limit_s=$(( 10#${h} * 3600 + 10#${m} * 60 + 10#${s} ))
  for mdl in ${models}; do
    local key="score:${VARIANT}:${mdl}:${runs// /,}"
    may_submit "${key}" || { cancel_all "${ids[@]}"; exit 1; }
    rid=$(sub "${key}" "X34V2_MODEL=${mdl}" "X34V2_RUNS=${runs}" "X34V2_PINS=${pins}" "X34V2_VARIANT=${VARIANT}" \
          "X34V2_LIMIT_S=${limit_s}" -- -p ice-gpu -t "${limit}" "--constraint=${GPU_CONSTRAINT}" \
          --job-name="X34v2-${mdl}" pace/x34v2_score.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
    ids+=("${rid}")
  done
  local dep; dep=$(IFS=:; echo "${ids[*]}")
  local o; o=$(sub "readout:$(date +%s)" X34V2_MODE=readout -- -p ice-cpu -t 4:00:00 --job-name=X34v2-readout \
              --dependency=afterany:"${dep}" pace/x34v2_cpu.sbatch) || { echo "readout submission failed; scoring jobs ${ids[*]} stay"; exit 1; }
  echo "score submitted: ${ids[*]}; readout ${o}"
}

extra() {
  local name="${2:?name}" path="${3:?path}" plan="${4:?plan}" kind="${5:?analysis kind}"
  [[ "${name}" =~ ^[a-z0-9_]+$ ]] || { echo "name must be [a-z0-9_]+"; exit 1; }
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

case "${1:?stage: prep | score | extra | readout}" in
  prep) prep ;;
  score) score ;;
  extra) extra "$@" ;;
  readout) o=$(sub "readout:$(date +%s)" X34V2_MODE=readout -- -p ice-cpu -t 4:00:00 --job-name=X34v2-readout pace/x34v2_cpu.sbatch) && echo "${o}" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
