#!/usr/bin/env bash
# ADR job launch from a cluster login node, in the frozen checkout. One GPU job per model and stage, one GPU type per
# model by explicit constraint: H100 80 GB for gemma4-31b-it and qwen3.8-27b (design section 7 cards), L40S otherwise.
# Every sbatch call carries --exclude=${EXCLUDE_NODES:-atl1-1-03-004-21-0,atl1-1-03-004-23-0} (both nodes with
# uncorrectable ECC errors) as an argument (SBATCH_EXCLUDE does not reach sbatch); exclude-pending applies the same list.
#   pace/ADR_submit.sh tokcheck            # the two pre-freeze token checks (CPU job; no tag needed)
#   pace/ADR_submit.sh smoke [model...]    # one smoke job per model (G-TOK, every cell of the 2 smoke families)
#   pace/ADR_submit.sh project [model...]  # raw projected GPU-hours per model from the smoke records (no job)
#   pace/ADR_submit.sh main [model...]     # one main job per named model (dev, audit, gates, conf if admitted);
#                                          # no chain between models; also resumes a model after a clean stop
#   pace/ADR_submit.sh exclude-pending     # scontrol update ExcNodeList on every pending ADR job of jobs.txt
# Without model names, smoke, project and main take QUEUE_ORDER. Models that are "not run (hardware)" under
# CARD_80GB = none, carry a status marker, are done, or already have a queued or running ADR job are not submitted.
# Token checks (design section 11): smoke and main skip mistral-7b-v0.3 or qwen3-8b (nothing is submitted for that
# model, with a REFUSED message) while its file under ADR_ROOT/tokcheck/ does not pass wf.research.adr.tokcheck.verify
# (G-TOK for all 14 letters and revision_ok at the required full revision; Mistral: system text in the last user
# turn). The other models are submitted; the script then exits 2. A main job for a model without a passed smoke
# record is refused the same way (that model only, exit 2).
# Time limits: smoke 60 min (L40S) or 120 min (H100); main 480 min (fixed). A main job
# that reaches its limit stops cleanly between families (SIGUSR1 two minutes before) and `main <model>` resumes it.
# Required environment (no cluster path is written in this file):
#   ADR_ROOT, ADR_CODE, ADR_SERVE_ENV, ADR_HF_CACHE   as in pace/ADR_gpu.sbatch
# Optional: EXCLUDE_NODES, ADR_ACCOUNT, ADR_QOS, ADR_NICE (default 0), ADR_PART_L40S (default "coc-gpu,ice-gpu"),
#   ADR_PART_H100 (default "ice-gpu"), ADR_PART_CPU (default "ice-cpu").
set -euo pipefail
ROOT="${ADR_ROOT:?}"; CODE="${ADR_CODE:?}"; SERVE="${ADR_SERVE_ENV:?}"; : "${ADR_HF_CACHE:?}"
PY="${SERVE}/bin/python"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/ADR_parameters.md"
EXCL="${EXCLUDE_NODES:-atl1-1-03-004-21-0,atl1-1-03-004-23-0}"
MAIN_MINUTES=480
TAGRE='^research-ADR-action-dependent-relevance-(params|deviation)-'
MODE="${1:?mode: tokcheck | smoke | project | main | exclude-pending}"
shift
cd "${CODE}"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }

[[ "$(git status --porcelain | wc -l | tr -d ' ')" == 0 ]] || { echo "dirty checkout"; exit 1; }
if [[ "${MODE}" == smoke || "${MODE}" == main ]]; then
  git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at an ADR params or deviation tag"; exit 1; }
fi
mkdir -p "${ROOT}/logs" "${ROOT}/scores"
COMMON=("--nice=${ADR_NICE:-0}" "--chdir=${ROOT}" "--exclude=${EXCL}")
[[ -n "${ADR_ACCOUNT:-}" ]] && COMMON+=(-A "${ADR_ACCOUNT}")
[[ -n "${ADR_QOS:-}" ]] && COMMON+=(-q "${ADR_QOS}")

models() {  # the named models (each must be an ADR model), or QUEUE_ORDER; without "not run (hardware)"
  pyc - "${PARAMS}" "$@" <<'PY'
import sys
from wf.research.adr import params as PR
p = PR.load(sys.argv[1])
named = sys.argv[2:]
bad = [m for m in named if m not in PR.MODELS]
if bad:
    raise SystemExit(f"not ADR models: {bad}")
hw = set(p.not_run_hardware())
for m in named:
    if m in hw:
        print(f"{m}: not run (hardware) under CARD_80GB = none; skipped", file=sys.stderr)
print(" ".join(m for m in (named or p.queue_order) if m not in hw))
PY
}

gpu_of() {  # <model> -> "partition constraint expect"
  case "$1" in
    gemma4-31b-it|qwen3.8-27b) echo "${ADR_PART_H100:-ice-gpu} gpu-h100 H100" ;;
    qwen3-8b|qwen3.5-9b|mistral-7b-v0.3) echo "${ADR_PART_L40S:-coc-gpu,ice-gpu} gpu-l40s L40S" ;;
    *) echo "unknown model $1" >&2; return 1 ;;
  esac
}

mem_of() { pyc -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].mem_gb)' "$1"; }

tokcheck_ok() {  # <model>: 0 if no token check is required or its file passes; prints the reason otherwise
  pyc -c 'import sys; from wf.research.adr import tokcheck as T; r = T.verify(sys.argv[1], sys.argv[2]); print(r or ""); sys.exit(1 if r else 0)' \
    "${ROOT}/tokcheck" "$1"
}

sub() {  # <model> <stage> <expect> sbatch-args... ; prints the job id; logs it in jobs.txt
  local model="$1" stage="$2" expect="$3" id tags
  shift 3
  id=$(env -u WF_ADR_TEST -u WF_ADR_MOCK_READER -u WF_ADR_MOCK_STOP_AFTER -u WF_ADR_MOCK_MERGE_NEWLINE \
       -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       ADR_ROOT="${ROOT}" ADR_CODE="${CODE}" ADR_SERVE_ENV="${SERVE}" ADR_HF_CACHE="${ADR_HF_CACHE}" \
       ADR_MODEL="${model}" ADR_STAGE="${stage}" ADR_EXPECT_GPU="${expect}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  tags=$(git tag --points-at HEAD | grep -E "${TAGRE}" | paste -sd, - || true)
  echo "$(date '+%F %T') ${tags:--} $(git rev-parse --short HEAD) ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

project() {  # per model: smoke status, seconds per prompt, raw projected scoring GPU-hours, main jobs at the limit
  pyc - "${ROOT}/scores" "${MAIN_MINUTES}" "$@" <<'PY'
import json, math, sys
from pathlib import Path
root, lim, ms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
for m in ms:
    p = root / m / "smoke" / "smoke.json"
    if not p.exists():
        print(m, "no-smoke", "nan", "nan", "nan"); continue
    s = json.loads(p.read_text())
    h = s["projected_scoring_gpu_hours"]
    print(m, "passed" if s.get("pass") else "failed", f"{s['seconds_per_prompt']:.4f}", f"{h:.3f}",
          math.ceil((h + 0.25) * 60 / (lim - 2)))
PY
}

active() {  # ADR job ids from jobs.txt still queued or running ($1 = squeue state filter, optional; $2 = model)
  local ids q
  ids=$(awk -v m="${2:-}" 'm == "" || $7 == "model=" m {print $5}' "${ROOT}/jobs.txt" 2>/dev/null \
        | grep -E '^[0-9]+$' | sort -u) || true
  q=$(squeue -h -u "$(id -un)" ${1:+-t "$1"} -o %i) || { echo "squeue failed" >&2; return 1; }
  q=$(sort -u <<< "${q}")
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

plan_gpu() {  # <stage> models...: prints "model:minutes" for each model to submit; returns 2 if a model was refused
  # (token check not passed; main: no passed smoke), after planning the others; exits 1 if squeue fails
  local stage="$1" m a mins part cons exp reason st refused=0
  shift
  for m in "$@"; do
    if ! reason=$(tokcheck_ok "${m}"); then
      echo "REFUSED ${m}: token check not passed (${reason}); not submitted, the other models proceed" >&2
      refused=1; continue
    fi
    [[ -f "${ROOT}/scores/status/${m}.json" ]] && { echo "${m}: status marker exists; skipped" >&2; continue; }
    a=$(active "" "${m}") || { echo "squeue failed: refused" >&2; exit 1; }
    [[ -z "${a// /}" ]] || { echo "${m}: ADR job(s) ${a}queued or running; skipped" >&2; continue; }
    read -r part cons exp < <(gpu_of "${m}")
    if [[ "${stage}" == smoke ]]; then
      [[ -f "${ROOT}/scores/${m}/smoke/smoke.json" ]] && { echo "${m}: smoke record exists; skipped" >&2; continue; }
      mins=60; [[ "${exp}" == H100 ]] && mins=120
    else
      [[ -f "${ROOT}/scores/${m}/conf/DONE.json" ]] && { echo "${m}: confirmatory done; skipped" >&2; continue; }
      if [[ -f "${ROOT}/scores/${m}/gates.json" ]] && ! pyc -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["gates"]["admitted"] else 1)' "${ROOT}/scores/${m}/gates.json"; then
        echo "${m}: not admitted on dev; skipped" >&2; continue
      fi
      st=$(project "${m}" | awk '{print $2}')
      if [[ "${st}" != passed ]]; then
        echo "REFUSED ${m}: smoke ${st}; main not submitted, the other models proceed" >&2
        refused=1; continue
      fi
      mins="${MAIN_MINUTES}"
    fi
    echo "${m}:${mins}"
  done
  (( refused == 0 )) || return 2
}

hhmm() { printf '%02d:%02d:00' $(($1 / 60)) $(($1 % 60)); }

pyc -m wf.research.adr.params check "${PARAMS}" >/dev/null
case "${MODE}" in
  tokcheck)
    mkdir -p "${ROOT}/tokcheck"
    id=$(sub tokcheck tokcheck none -p "${ADR_PART_CPU:-ice-cpu}" "${CODE}/pace/ADR_tokcheck.sbatch") \
      || { echo "tokcheck job launch failed"; exit 1; }
    echo "tokcheck: submitted ${id}" ;;
  smoke|main)
    ms=$(models "$@") || exit 1
    # shellcheck disable=SC2086
    prc=0
    plan=$(plan_gpu "${MODE}" ${ms}) || prc=$?
    (( prc == 0 || prc == 2 )) || exit 1
    [[ -n "${plan}" ]] || { echo "no model left to submit"; exit "${prc}"; }
    for pm in ${plan}; do
      m="${pm%%:*}"; mins="${pm##*:}"
      read -r part cons exp < <(gpu_of "${m}")
      id=$(sub "${m}" "${MODE}" "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
           -t "$(hhmm "${mins}")" "${CODE}/pace/ADR_gpu.sbatch") || { echo "${MODE} job launch for ${m} failed"; exit 1; }
      echo "${m}: submitted ${MODE} ${id} (limit ${mins} min)"
    done
    (( prc == 0 )) || { echo "REFUSED: at least one model was not submitted (see the REFUSED lines above); exit 2"; exit 2; } ;;
  project)
    ms=$(models "$@") || exit 1
    echo "model smoke seconds_per_prompt projected_scoring_gpu_hours main_jobs_at_${MAIN_MINUTES}_min"
    # shellcheck disable=SC2086
    project ${ms} ;;
  exclude-pending)
    pend=$(active PD) || { echo "squeue failed: refused"; exit 1; }
    for id in ${pend}; do
      scontrol update JobId="${id}" ExcNodeList="${EXCL}" && echo "${id}: ExcNodeList=${EXCL}"
    done
    [[ -n "${pend// /}" ]] || echo "no pending ADR job" ;;
  *) echo "unknown mode ${MODE}"; exit 1 ;;
esac
