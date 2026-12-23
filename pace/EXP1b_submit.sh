#!/usr/bin/env bash
# EXP1b job launch from a cluster login node, in the frozen checkout. One GPU job per model, one GPU type per model by
# explicit constraint: L40S for qwen3-8b and qwen3.5-9b, H100 80 GB for gemma4-31b-it. Every sbatch call carries
# --exclude=${EXCLUDE_NODES:-atl1-1-03-004-21-0,atl1-1-03-004-23-0} (both nodes with uncorrectable ECC errors) as an
# argument (SBATCH_EXCLUDE does not reach sbatch); exclude-pending applies the same list.
#   pace/EXP1b_submit.sh trigger          # the run-condition record from EXP1's metrics.json (rule W; no job)
#   pace/EXP1b_submit.sh smoke            # one smoke job per run model (tokenization gate, timing)
#   pace/EXP1b_submit.sh project          # raw projected GPU-hours per model from the smoke records (no job)
#   pace/EXP1b_submit.sh main             # main jobs (practice, gates, evaluation), one model at a time in
#                                         # QUEUE_ORDER (afterany chain); also resumes after a clean stop
#   pace/EXP1b_submit.sh analysis         # the analysis job (CPU)
#   pace/EXP1b_submit.sh exclude-pending  # scontrol update ExcNodeList on every pending EXP1b job of jobs.txt
# Schedule guard (design 3.2): every mode, the smoke included, refuses unless EXP1's metrics.json (EXP1B_EXP1_METRICS)
# exists and the run-condition record is committed in this checkout and carries that file's SHA-256 (trigger mode
# needs only the metrics file: it makes the record). Models that are "not run (hardware)" under CARD_80GB = none,
# "not run (run condition not met)" in the record, refused, or done are never submitted.
# Required environment (no cluster path is written in this file):
#   EXP1B_ROOT, EXP1B_CODE, EXP1B_SERVE_ENV, EXP1B_HF_CACHE, EXP1B_EXP1_METRICS   as in pace/EXP1b_gpu.sbatch
#   EXP1B_USED_GPUH   study GPU-hours used OUTSIDE the jobs in jobs.txt (0 if none), for smoke and main
# Optional (deviation D-G1): EXP1B_RECORD_REL, the committed run-condition record of this root (default the record
#   above); EXP1B_ONLY_MODELS, space-separated models scored in this root (default all the record marks "run").
# Optional: EXCLUDE_NODES, EXP1B_ACCOUNT, EXP1B_QOS, EXP1B_NICE (default 0), EXP1B_PART_L40S (default
#   "coc-gpu,ice-gpu"), EXP1B_PART_H100 (default "ice-gpu"), EXP1B_PART_CPU (default "ice-cpu").
# `project` prints raw projections only.
set -euo pipefail
ROOT="${EXP1B_ROOT:?}"; CODE="${EXP1B_CODE:?}"; SERVE="${EXP1B_SERVE_ENV:?}"; : "${EXP1B_HF_CACHE:?}"
METRICS="${EXP1B_EXP1_METRICS:-}"
PY="${SERVE}/bin/python"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1b_parameters.md"
RECORD_REL="${EXP1B_RECORD_REL:-notes/research/paperA_cpu/designs/EXP1b_run_condition.json}"   # D-G1: a committed record of this folder
[[ "${RECORD_REL}" =~ ^notes/research/paperA_cpu/designs/EXP1b_run_condition[A-Za-z0-9._-]*\.json$ ]] \
  || { echo "EXP1B_RECORD_REL ${RECORD_REL} is not an EXP1b run-condition record path: refused"; exit 2; }
EXCL="${EXCLUDE_NODES:-atl1-1-03-004-21-0,atl1-1-03-004-23-0}"
MODE="${1:?mode: trigger | smoke | project | main | analysis | exclude-pending}"
cd "${CODE}"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }

# ---- schedule guard, before anything else
if [[ "${MODE}" == trigger ]]; then
  pyc -m wf.research.lsqb.guard --code "${CODE}" --exp1-metrics "${METRICS}" --metrics-only || exit 1
else
  pyc -m wf.research.lsqb.guard --code "${CODE}" --exp1-metrics "${METRICS}" --record "${RECORD_REL}" || exit 1
fi
[[ "${EXP1B_GUARD_ONLY:-0}" == 1 ]] && exit 0     # tests: the guard alone

TAGRE='^research-EXP1b-state-posterior-(params|runcond|deviation)-'
if [[ "${MODE}" != trigger ]]; then
  git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at an EXP1b params, run-condition or deviation tag"; exit 1; }
fi
[[ "$(git status --porcelain | wc -l | tr -d ' ')" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs" "${ROOT}/scores"
COMMON=("--nice=${EXP1B_NICE:-0}" "--chdir=${ROOT}" "--exclude=${EXCL}")
[[ -n "${EXP1B_ACCOUNT:-}" ]] && COMMON+=(-A "${EXP1B_ACCOUNT}")
[[ -n "${EXP1B_QOS:-}" ]] && COMMON+=(-q "${EXP1B_QOS}")

models() {  # QUEUE_ORDER without "not run (hardware)" and without models the record marks "not run"
  pyc - "${PARAMS}" "${CODE}/${RECORD_REL}" "${METRICS}" <<'PY'
import os, sys
from wf.research.lsqb import params as PR, trigger as T
p = PR.load(sys.argv[1])
rec = T.load_record(sys.argv[2], sys.argv[3])
hw = set(p.not_run_hardware())
only = os.environ.get("EXP1B_ONLY_MODELS", "").split()     # D-G1: the models scored in this root (default: all)
bad = [m for m in only if m not in PR.MODELS]
if bad:
    sys.exit(f"EXP1B_ONLY_MODELS: unknown model(s) {bad}: refused")
print(" ".join(m for m in p.queue_order if m not in hw and T.is_run(rec, m) and (not only or m in only)))
PY
}

gpu_of() {  # <model> -> "partition constraint expect"
  case "$1" in
    gemma4-31b-it) echo "${EXP1B_PART_H100:-ice-gpu} gpu-h100 H100" ;;
    qwen3-8b|qwen3.5-9b) echo "${EXP1B_PART_L40S:-coc-gpu,ice-gpu} gpu-l40s L40S" ;;
    *) echo "unknown model $1" >&2; return 1 ;;
  esac
}

mem_of() { pyc -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].mem_gb)' "$1"; }

sub() {  # <model> <stage> <expect> sbatch-args... ; prints the job id; logs it in jobs.txt
  local model="$1" stage="$2" expect="$3" id
  shift 3
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u WF_LSQ_TEST -u WF_LSQB_TEST -u PYTHONPATH \
       -u HF_HUB_CACHE -u TRANSFORMERS_CACHE EXP1B_ROOT="${ROOT}" EXP1B_CODE="${CODE}" EXP1B_SERVE_ENV="${SERVE}" \
       EXP1B_HF_CACHE="${EXP1B_HF_CACHE}" EXP1B_EXP1_METRICS="${METRICS}" EXP1B_RECORD_REL="${RECORD_REL}" \
       EXP1B_MODEL="${model}" \
       EXP1B_STAGE="${stage}" EXP1B_EXPECT_GPU="${expect}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git tag --points-at HEAD | grep -E "${TAGRE}" | paste -sd, -) $(git rev-parse --short HEAD) ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

project() {  # per model: smoke status, seconds per prompt, raw projected scoring GPU-hours (no multiplier)
  pyc - "${ROOT}/scores" "$@" <<'PY'
import json, sys
from pathlib import Path
root, ms = Path(sys.argv[1]), sys.argv[2:]
for m in ms:
    p = root / m / "smoke" / "smoke.json"
    if not p.exists():
        print(m, "no-smoke", "nan", "nan"); continue
    s = json.loads(p.read_text())
    print(m, "passed" if s.get("pass") else "failed", f"{s['seconds_per_prompt']:.4f}",
          f"{s['projected_scoring_gpu_hours']:.3f}")
PY
}

active() {  # EXP1b job ids from jobs.txt still queued or running ($1 = squeue state filter, optional)
  local ids q
  ids=$(awk '{print $5}' "${ROOT}/jobs.txt" 2>/dev/null | grep -E '^[0-9]+$' | sort -u) || true
  q=$(squeue -h -u "$(id -un)" ${1:+-t "$1"} -o %i) || { echo "squeue failed" >&2; return 1; }
  q=$(sort -u <<< "${q}")
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

used_gpuh() {  # sacct ElapsedRaw over the GPU jobs of jobs.txt, plus EXP1B_USED_GPUH
  local ids secs=0
  ids=$(awk '$6 ~ /^stage=(smoke|main)$/ {print $5}' "${ROOT}/jobs.txt" 2>/dev/null | sort -u | paste -sd, -)
  if [[ -n "${ids}" ]]; then
    secs=$(sacct -n -X -P -j "${ids}" -o ElapsedRaw) || { echo "sacct failed" >&2; return 1; }
    secs=$(awk '{s += $1} END {print s + 0}' <<< "${secs}")
  fi
  awk -v s="${secs}" -v l="${EXP1B_USED_GPUH:?set EXP1B_USED_GPUH (0 if none)}" 'BEGIN{printf "%.4f\n", s / 3600 + l}'
}

budget() { pyc -c 'import sys; from wf.research.lsqb import params as PR; print(PR.load(sys.argv[1]).budget_gpuh)' "${PARAMS}"; }

no_active() { local a; a=$(active) || { echo "squeue failed: refused"; exit 1; }
  [[ -z "${a// /}" ]] || { echo "EXP1b jobs still queued or running: ${a}"; exit 1; }; }

pyc -m wf.research.lsqb.params check "${PARAMS}" >/dev/null
case "${MODE}" in
  trigger)
    mkdir -p "${ROOT}/run_condition"
    pyc -m wf.research.lsqb.trigger --exp1-metrics "${METRICS}" --out "${ROOT}/run_condition/EXP1b_run_condition.json"
    echo "record written to ROOT/run_condition/; copy it to ${RECORD_REL}, commit it by name and tag the commit" \
         "research-EXP1b-state-posterior-runcond-<date> before any other mode" ;;
  smoke)
    no_active
    pyc -m wf.research.ls.frozen --materialize "${ROOT}/items" >/dev/null
    plan=(); need=0
    for m in $(models); do
      [[ -f "${ROOT}/scores/${m}/smoke/smoke.json" ]] && { echo "${m}: smoke record exists; skipped"; continue; }
      [[ -f "${ROOT}/scores/status/${m}.json" ]] && { echo "${m}: status marker exists; skipped"; continue; }
      read -r part cons exp < <(gpu_of "${m}")
      mins=60; [[ "${exp}" == H100 ]] && mins=120
      plan+=("${m}:${mins}"); need=$((need + mins))
    done
    b=$(budget); used=$(used_gpuh) || { echo "GPU-hours used could not be computed: refused"; exit 1; }
    awk -v b="${b}" -v u="${used}" -v n="${need}" 'BEGIN{exit !(u + n / 60 <= b)}' \
      || { echo "smoke limits ${need} min + used ${used} GPU-h exceed BUDGET_GPUH ${b}: refused"; exit 1; }
    for pm in ${plan[@]+"${plan[@]}"}; do
      m="${pm%%:*}"; mins="${pm##*:}"
      read -r part cons exp < <(gpu_of "${m}")
      sub "${m}" smoke "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
        -t "$((mins / 60)):00:00" "${CODE}/pace/EXP1b_gpu.sbatch" || { echo "smoke job launch for ${m} failed"; exit 1; }
    done ;;
  project)
    project $(models) ;;
  main)
    no_active
    table=$(project $(models))
    todo=(); total=0
    for m in $(models); do
      [[ -f "${ROOT}/scores/${m}/evaluation/DONE.json" ]] && continue
      [[ -f "${ROOT}/scores/status/${m}.json" ]] && { echo "${m}: status marker; skipped"; continue; }
      st=$(awk -v m="${m}" '$1 == m {print $2}' <<< "${table}")
      [[ "${st}" == passed ]] || { echo "${m}: smoke ${st:-missing}: refused"; exit 1; }
      h=$(awk -v m="${m}" '$1 == m {print $4}' <<< "${table}")
      # limit: 1.5 x (projection + 0.25 h loading), rounded up to 15 min, at least 60 min
      mins=$(awk -v h="${h}" 'BEGIN{m = int((1.5 * (h + 0.25) * 60 + 14) / 15) * 15; if (m < 60) m = 60; print m}')
      todo+=("${m}:${mins}"); total=$((total + mins))
    done
    [[ ${#todo[@]} -gt 0 ]] || { echo "no model left to score"; exit 0; }
    b=$(budget); used=$(used_gpuh) || { echo "GPU-hours used could not be computed: refused"; exit 1; }
    awk -v b="${b}" -v u="${used}" -v n="${total}" 'BEGIN{exit !(u + n / 60 <= b)}' \
      || { echo "main limits ${total} min + used ${used} GPU-h exceed BUDGET_GPUH ${b}: refused"; exit 1; }
    dep=()
    for pm in "${todo[@]}"; do
      m="${pm%%:*}"; mins="${pm##*:}"
      read -r part cons exp < <(gpu_of "${m}")
      id=$(sub "${m}" main "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
           -t "$((mins / 60)):$(printf %02d $((mins % 60))):00" ${dep[@]+"${dep[@]}"} "${CODE}/pace/EXP1b_gpu.sbatch") \
        || { echo "main job launch for ${m} failed"; exit 1; }
      echo "${m}: submitted ${id} (limit ${mins} min)"
      dep=(--dependency=afterany:"${id}")
    done ;;
  analysis)
    no_active
    sub all analysis none -p "${EXP1B_PART_CPU:-ice-cpu}" "${CODE}/pace/EXP1b_analysis.sbatch" ;;
  exclude-pending)
    pend=$(active PD) || { echo "squeue failed: refused"; exit 1; }
    for id in ${pend}; do
      scontrol update JobId="${id}" ExcNodeList="${EXCL}" && echo "${id}: ExcNodeList=${EXCL}"
    done
    [[ -n "${pend// /}" ]] || echo "no pending EXP1b job" ;;
  *) echo "unknown mode ${MODE}"; exit 1 ;;
esac
