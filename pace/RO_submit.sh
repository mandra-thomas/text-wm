#!/usr/bin/env bash
# RO submission from the ICE login node, by the coordinator only, from an immutable per-tag execution folder:
#   /storage/ice1/2/1/gmat3/research/RO/exec/<tag>/pace/RO_submit.sh <stage> [args]
# The code folder is derived from this script's own location (never a shared code/ checkout); it must be
# exec/<tag> with the checkout exactly at <tag> and a clean tree. Outputs: /storage/ice1/2/1/gmat3/research/RO/runs/.
#
#   RO_submit.sh smoke            contrast-blind smoke: the four anchors in ONE 48 GB+ GPU job (0:18 limit, <= 0.3
#                                 GPU-h; an equal fixed slot per model), neutral line and smoke partition only; readout
#                                 + cost projection at its end and again as a CPU job afterany (survives a killed job)
#                                 (runs/smoke/<tag>/smoke_gate.json). Any research-RO-(smoke|design-frozen|deviation)- tag.
#   RO_submit.sh smoke-strong     optional: one job per stronger model (node-local download inside its limit)
#   RO_submit.sh main PLAN        PLAN = lean2 | lean | minimal | preferred | expanded; needs a design-frozen or deviation tag and
#                                 a passed smoke gate (RO_SMOKE_GATE=path, default: newest passed one). Anchors packed
#                                 into RO_SHARDS jobs (default 2), one job per stronger model; limits = 1.5 x the
#                                 slowest-allowed-class projection of the job's models (at least 1 h), --time-min 1:00:00
#                                 (the job reads its granted end time). Output folder runs/${RO_RUN:-main-PLAN}.
#   RO_submit.sh sheet  PLAN      CPU: the arm-blind certification sheet from the plan's runs, afterany its GPU jobs
#   RO_submit.sh report PLAN      CPU: certification check, then the readout (contrasts only if certification passed)
#   RO_submit.sh cost             prints the cost table of the newest passed smoke gate (no submission)
# Every job: -A coc -q coc-ice, GPU jobs -p ice-gpu with a bracketed constraint, --nice=${RO_NICE:-0},
# --deadline=2026-12-16T21:00:00. A stage is submitted once; RO_RESUBMIT=1 allows ONE more submission of it (it
# resumes from the saved generations), only when none of its earlier jobs is queued or running. jobs.txt lines:
#   date time tag sha stage=<stage> sub=<submission id> <job id> sbatch ...
set -euo pipefail
EXEC_BASE=/storage/ice1/2/1/gmat3/research/RO/exec
RUNS=/storage/ice1/2/1/gmat3/research/RO/runs
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TAG="$(basename "${CODE}")"
[[ "$(dirname "${CODE}")" == "${EXEC_BASE}" ]] || { echo "this helper is in ${CODE}, not in ${EXEC_BASE}/<tag>: refused"; exit 1; }
[[ "$(git -C "${CODE}" describe --exact-match --tags HEAD 2>/dev/null)" == "${TAG}" ]] \
  || { echo "${CODE} is not checked out exactly at tag ${TAG}: refused"; exit 1; }
[[ -z "$(git -C "${CODE}" status --porcelain)" ]] || { echo "dirty checkout (untracked files included): refused"; exit 1; }
STAGE="${1:?stage}"
case "${STAGE}" in
  smoke|smoke-strong|smoke-readout|cost) pat='^research-RO-(smoke|design-frozen|deviation)-' ;;
  *) pat='^research-RO-(design-frozen|deviation)-' ;;
esac
[[ "${TAG}" =~ ${pat} ]] || { echo "stage ${STAGE} cannot run from tag ${TAG}"; exit 1; }
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
mkdir -p "${RUNS}/logs"
touch "${RUNS}/jobs.txt"
COMMON=(-A coc -q coc-ice "--nice=${RO_NICE:-0}" --deadline=2026-12-16T21:00:00)
C48="${RO_C48:-(gpu-l40s|gpu-h100|gpu-h200)}"   # brackets: ICE appends &cuda13; no A40 (review 7: 3-4x slower)
C80="(gpu-h100|gpu-h200)"
SUBID="$(date +%s)$$"
ANCHORS="qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct"

job_ids() { { grep -oE "stage=$1 sub=[0-9]+ [0-9]+ " "${RUNS}/jobs.txt" || true; } | awk '{print $3}' | sort -u; }
active() { comm -12 <(job_ids "$1") <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' '; }
guard() {
  local n_sub a
  n_sub=$( { grep -oE "stage=$1 sub=[0-9]+ " "${RUNS}/jobs.txt" || true; } | sort -u | wc -l)
  if (( n_sub > 0 )); then
    [[ "${RO_RESUBMIT:-}" == 1 ]] || { echo "stage $1 already submitted ${n_sub} time(s); RO_RESUBMIT=1 to resume it once"; exit 1; }
    (( n_sub < 2 )) || { echo "stage $1 was already resubmitted once"; exit 1; }
    a=$(active "$1"); [[ -z "${a// /}" ]] || { echo "earlier jobs of stage $1 still queued or running: ${a}"; exit 1; }
  fi
}
sub() {  # <stage> sbatch-args...: prints the job id and logs it
  local stage=$1 id; shift
  id=$(cd "${RUNS}" && env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH \
       RO_EXEC="${CODE}" RO_EXPECT_TAG="${TAG}" sbatch --parsable --export=ALL "${COMMON[@]}" \
       "--output=${RUNS}/logs/%x_%j.out" "--error=${RUNS}/logs/%x_%j.err" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git -C "${CODE}" rev-parse --short HEAD) stage=${stage} sub=${SUBID} ${id} sbatch ${COMMON[*]} $*" >> "${RUNS}/jobs.txt"
  echo "${id}"
}
smoke_gate() {  # the smoke gate to size jobs with: RO-D5 (review B1) requires it to pass the preflight for this checkout
  local g
  for g in ${RO_SMOKE_GATE:-$(ls -t "${RUNS}"/smoke/*/smoke_gate.json 2>/dev/null)}; do
    if PYTHONPATH="${CODE}" "${PY}" -m wf.research.ro.preflight ${PLAN:+--plan "${PLAN}"} --gate "${g}" >/dev/null 2>&1; then echo "${g}"; return; fi
  done
  echo ""
}
smoke_gate_any() {  # the newest passed gate of any commit, for the cost table only
  local g
  for g in $(ls -t "${RUNS}"/smoke/*/smoke_gate.json 2>/dev/null); do
    if "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] is True else 1)' "${g}"; then echo "${g}"; return; fi
  done
  echo ""
}
limit_for() {  # <plan> <models...> -> "H:MM:00 projected-seconds-per-model..." (limit = 1.5 x slowest-class projection)
  local plan=$1; shift
  PYTHONPATH="${CODE}" "${PY}" - "$(smoke_gate)" "${plan}" "$@" <<'PY'
import json, math, sys
gate, plan, models = sys.argv[1], sys.argv[2], sys.argv[3:]
c = json.load(open(gate))["cost"]["plans"][plan]["per_model"]
secs = [c[m]["seconds_slowest_class"] for m in models]
minutes = max(60, math.ceil(1.5 * sum(secs) / 60 / 15) * 15)
print(f"{minutes // 60}:{minutes % 60:02d}:00", *[int(s) for s in secs])
PY
}

case "${STAGE}" in
  smoke)
    guard smoke
    id=$(RO_STAGE=smoke RO_MODELS="${ANCHORS}" RO_LIMIT_S=1080 RO_MARGIN=60 \
      sub smoke -p ice-gpu -t 0:18:00 "--constraint=${C48}" --mem=64G --job-name=RO-smoke "${CODE}/pace/RO_gpu.sbatch")
    echo "${id}"
    RO_STAGE=smoke-readout RO_MODELS="${ANCHORS}" \
      sub smoke-readout -p ice-cpu -t 0:10:00 --mem=8G --job-name=RO-smoke-readout --dependency="afterany:${id}" \
      "${CODE}/pace/RO_cpu.sbatch" ;;
  smoke-strong)
    guard smoke-strong
    RO_STAGE=smoke RO_MODELS="qwen3.5-9b" RO_LIMIT_S=2400 RO_MARGIN=60 \
      sub smoke-strong -p ice-gpu -t 0:40:00 "--constraint=${C48}" --mem=96G --job-name=RO-smoke9 "${CODE}/pace/RO_gpu.sbatch"
    for m in qwen3.8-27b gemma4-31b-it; do
      RO_STAGE=smoke RO_MODELS="${m}" RO_LIMIT_S=3600 RO_MARGIN=60 \
        sub smoke-strong -p ice-gpu -t 1:00:00 "--constraint=${C80}" --mem=160G --job-name=RO-smoke80 "${CODE}/pace/RO_gpu.sbatch"
    done ;;
  smoke-readout)  # by hand, e.g. after smoke-strong: RO_MODELS="a b c" pace/RO_submit.sh smoke-readout
    RO_STAGE=smoke-readout RO_MODELS="${RO_MODELS:-${ANCHORS}}" \
      sub smoke-readout -p ice-cpu -t 0:10:00 --mem=8G --job-name=RO-smoke-readout "${CODE}/pace/RO_cpu.sbatch" ;;
  main)
    PLAN="${2:?plan}"
    [[ "${PLAN}" =~ ^(lean2|lean|minimal|preferred|expanded)$ ]] || { echo "unknown plan ${PLAN}"; exit 1; }
    guard "main-${PLAN}"
    [[ -n "$(smoke_gate)" ]] || { echo "no smoke gate passes the preflight for this checkout (python -m wf.research.ro.preflight): refused"; exit 1; }
    RUN_NAME="${RO_RUN:-main-${PLAN}}"
    read -r -a PM < <(PYTHONPATH="${CODE}" "${PY}" -c 'import sys; from wf.research.ro import config as C; print(" ".join(C.PLANS[sys.argv[1]]["models"]))' "${PLAN}")
    A=(); S=(); for m in "${PM[@]}"; do case " ${ANCHORS} " in *" ${m} "*) A+=("${m}") ;; *) S+=("${m}") ;; esac; done
    n=${RO_SHARDS:-2}
    for ((i = 0; i < n; i++)); do
      pack=(); for ((j = i; j < ${#A[@]}; j += n)); do pack+=("${A[$j]}"); done
      (( ${#pack[@]} )) || continue
      read -r T PROJ < <(limit_for "${PLAN}" "${pack[@]}")
      RO_STAGE=main RO_PLAN="${PLAN}" RO_RUN="${RUN_NAME}" RO_MODELS="${pack[*]}" RO_PROJ="${PROJ}" RO_MARGIN=240 \
        sub "main-${PLAN}" -p ice-gpu -t "${T}" --time-min=1:00:00 "--constraint=${C48}" --mem=64G \
        --job-name=RO-main "${CODE}/pace/RO_gpu.sbatch"
    done
    for m in "${S[@]}"; do
      read -r T PROJ < <(limit_for "${PLAN}" "${m}")
      cons="${C48}"; mem=96G
      if [[ "${m}" != qwen3.5-9b ]]; then cons="${C80}"; mem=160G; fi
      RO_STAGE=main RO_PLAN="${PLAN}" RO_RUN="${RUN_NAME}" RO_MODELS="${m}" RO_PROJ="${PROJ}" RO_MARGIN=240 \
        sub "main-${PLAN}" -p ice-gpu -t "${T}" --time-min=1:00:00 "--constraint=${cons}" --mem="${mem}" \
        --job-name=RO-main "${CODE}/pace/RO_gpu.sbatch"
    done ;;
  sheet|report)
    PLAN="${2:?plan}"
    guard "${STAGE}-${PLAN}"
    deps=$(job_ids "main-${PLAN}" | paste -sd: -)
    dep=(); [[ -n "${deps}" ]] && dep=(--dependency=afterany:"${deps}")
    RO_STAGE="${STAGE}" RO_PLAN="${PLAN}" RO_RUN="${RO_RUN:-main-${PLAN}}" \
      sub "${STAGE}-${PLAN}" -p ice-cpu -t 0:30:00 --mem=16G --job-name="RO-${STAGE}" "${dep[@]}" \
      "${CODE}/pace/RO_cpu.sbatch" ;;
  cost)
    g=$(smoke_gate_any); [[ -n "${g}" ]] || { echo "no passed smoke gate"; exit 1; }
    PYTHONPATH="${CODE}" "${PY}" -m wf.research.ro.cost --smoke-gate "${g}" ;;
  *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
