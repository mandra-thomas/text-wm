#!/usr/bin/env bash
# EXP1 submission from a cluster login node, in the frozen checkout (EXP1_RUNBOOK.md). One GPU job per model, one GPU
# type per model by explicit constraint (section 10): L40S for the 7-9B models, H100 80 GB for Qwen3.8-27B and
# Gemma-4-31B. Models are taken from the tagged addendum (MODELS, QUEUE_ORDER); models that are "not run (hardware)"
# under CARD_80GB = none are never submitted.
#   pace/EXP1_submit.sh smoke     # one smoke job per model (contrast-blind: tokenization, GC, caches, timing)
#   pace/EXP1_submit.sh project   # prints the projected GPU-hours per model from the smoke records (no job)
#   pace/EXP1_submit.sh chain     # starts the sequential main chain: the first unfinished model in QUEUE_ORDER
#   pace/EXP1_submit.sh next      # one chain step (called by the main job's exit and budget traps; see below)
#   pace/EXP1_submit.sh resubmit  # after a stopped chain (crash or time limit): one chain step without the crash check
#   pace/EXP1_submit.sh analysis  # the analysis job alone (after every model is complete or marked)
#   pace/EXP1_submit.sh full <model>...  # deviation D1 (2026-12-22): main jobs for the named models only, at once
# full (D1, orchestration only): submits the main job of each named model without waiting for jobs of OTHER models.
# Every model is checked first and nothing is submitted if one fails: in MODELS/QUEUE_ORDER and not "not run
# (hardware)", not complete (DONE.json), no status marker (a refused GC or other marker is final), a passed smoke
# record, no queued or running job of the same model in jobs.txt. Time limit as a chain step: min(1.5 x projection,
# remainder less 5 minutes), ceiling-bound when the remainder binds; the remainder here also subtracts the unexpired
# time limits of every queued or running EXP1 GPU job (sacct TimelimitRaw - ElapsedRaw), so that concurrent limits and
# the time used never sum to more than BUDGET_GPUH. A remainder under 15 minutes refuses (no marker is written; the
# chain's ceiling rule is unchanged). Jobs are logged in jobs.txt with mode=full; their exit trap's `next` call takes no
# chain step (it would otherwise submit models the operator did not name). After them, `resubmit` or `full` continues;
# the analysis is submitted by `analysis` (or by a later chain step).
# D2 (2026-12-22): the scorer refuses to resume a model folder whose run_meta.json another commit wrote (section 10),
# so a model whose only saved work is a smoke from an earlier tag gets a fresh folder first: pace/EXP1_seed_full.py
# checks every named model (nothing but the smoke saved; scoring code wf/, weights revision, addendum hash, GPU name and
# stack equal to the smoke's), then moves each such folder aside with the scorer's set-aside (logged; nothing deleted)
# and copies the smoke records into the fresh folder with their SHA-256; then the jobs are submitted.
# Every sbatch (all stages) carries --exclude of the two L40S nodes that threw uncorrectable ECC errors (D1).
# The main chain (implementation clarification 18, review M1-M3): models run ONE AT A TIME in QUEUE_ORDER; each main
# job, when it ends, submits the next step. A step computes the GPU-hours used (sum of sacct ElapsedRaw over the GPU
# jobs in jobs.txt, plus EXP1_USED_GPUH) and the remainder of BUDGET_GPUH, then:
#   - if the model the calling job ran ended incomplete and unmarked (crash, or the 1.5 x projection limit hit), the
#     chain STOPS (the operator investigates and uses resubmit);
#   - if less than 15 minutes remain, every unfinished model is marked "not run (budget)" (detail: projection,
#     remainder, used, time) and the analysis is submitted;
#   - otherwise the next unfinished model in QUEUE_ORDER is submitted with time limit min(1.5 x projection, remainder
#     less a 5-minute safety margin for the exit trap and KillWait, review R6);
#     when the remainder binds (EXP1_CEILING_BOUND=1) the job marks its model "not run (budget)" at its time limit
#     (SIGUSR1 two minutes before), which is when the ceiling is reached. The limits of the running job and the time
#     already used never sum to more than BUDGET_GPUH.
#   - when no model is left, the analysis is submitted.
# A model whose smoke refused (marker "not assessable (refused: ...)") is settled and never submitted. A model with no
# passed smoke and no marker stops the chain. budget/<model>.json records each step's figures.
# Required environment (no cluster path is written in this file):
#   EXP1_ROOT, EXP1_CODE, EXP1_SERVE_ENV, EXP1_HF_CACHE    as in pace/EXP1_gpu.sbatch
#   EXP1_LS_ROOT         stored LS run root (research_2026-12/LS), read by the analysis job (6.5 bridge)
#   EXP1_USED_GPUH       GPU-hours of this study used OUTSIDE the jobs in jobs.txt (0 when every study GPU job was
#                        submitted by this script), required by chain and resubmit; ADDED to the sacct sum (review R8:
#                        the earlier maximum undercounted when the ledger figure held hours outside jobs.txt)
# Optional: EXP1_ACCOUNT, EXP1_QOS (passed as -A / -q when set), EXP1_NICE (default 0), EXP1_DEADLINE (--deadline when
#   set), EXP1_PART_L40S (default "coc-gpu,ice-gpu"), EXP1_PART_H100 (default "ice-gpu"), EXP1_CONSTRAINT_L40S (default
#   "gpu-l40s"), EXP1_CONSTRAINT_H100 (default "gpu-h100"), EXP1_PART_CPU (default "ice-cpu").
# Variables reach jobs through the environment, never through --export=ALL,VAR=a,b (a comma would cut the value).
set -euo pipefail
ROOT="${EXP1_ROOT:?}"; CODE="${EXP1_CODE:?}"; SERVE="${EXP1_SERVE_ENV:?}"; : "${EXP1_HF_CACHE:?}" "${EXP1_LS_ROOT:?}"
PY="${SERVE}/bin/python"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1_parameters.md"
cd "${CODE}"
git tag --points-at HEAD | grep -qE '^research-EXP1-house-qfree-(params|deviation)-' \
  || { echo "HEAD is not at an EXP1 addendum or deviation tag"; exit 1; }
[[ "$(git status --porcelain | wc -l | tr -d ' ')" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs" "${ROOT}/scores"
EXCLUDE_NODES="atl1-1-03-004-21-0,atl1-1-03-004-23-0"   # D1: uncorrectable ECC errors on both (22 Dec)
COMMON=("--nice=${EXP1_NICE:-0}" "--chdir=${ROOT}" "--exclude=${EXCLUDE_NODES}")
[[ -n "${EXP1_ACCOUNT:-}" ]] && COMMON+=(-A "${EXP1_ACCOUNT}")
[[ -n "${EXP1_QOS:-}" ]] && COMMON+=(-q "${EXP1_QOS}")
[[ -n "${EXP1_DEADLINE:-}" ]] && COMMON+=("--deadline=${EXP1_DEADLINE}")

pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }

models() {  # the addendum's QUEUE_ORDER without the models that are not run (hardware)
  pyc - "${PARAMS}" <<'PY'
import sys
from wf.research.lsq import params as PR
p = PR.load(sys.argv[1])
hw = set(p.not_run_hardware())
print(" ".join(m for m in p.queue_order if m not in hw))
PY
}

gpu_of() {  # <model> -> "partition constraint expect" (one GPU type per model)
  case "$1" in
    qwen3.8-27b|gemma4-31b-it) echo "${EXP1_PART_H100:-ice-gpu} ${EXP1_CONSTRAINT_H100:-gpu-h100} H100" ;;
    *) echo "${EXP1_PART_L40S:-coc-gpu,ice-gpu} ${EXP1_CONSTRAINT_L40S:-gpu-l40s} L40S" ;;
  esac
}

sub() {  # <model> <stage> <expect> sbatch-args... ; prints the job id; logs a successful submission in jobs.txt
  local model="$1" stage="$2" expect="$3" id
  shift 3
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u WF_LSQ_TEST -u PYTHONPATH -u HF_HUB_CACHE \
       -u TRANSFORMERS_CACHE EXP1_ROOT="${ROOT}" EXP1_CODE="${CODE}" EXP1_SERVE_ENV="${SERVE}" \
       EXP1_HF_CACHE="${EXP1_HF_CACHE}" EXP1_MODEL="${model}" EXP1_STAGE="${stage}" EXP1_EXPECT_GPU="${expect}" \
       EXP1_CEILING_BOUND="${SUB_BOUND:-0}" EXP1_LS_ROOT="${EXP1_LS_ROOT}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git tag --points-at HEAD | grep -E '^research-EXP1-house-qfree-(params|deviation)-' | paste -sd, -) $(git rev-parse --short HEAD) ${id} stage=${stage} model=${model}${SUB_MODE:+ mode=${SUB_MODE}} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

mem_of() { pyc -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].mem_gb)' "$1"; }

project() {  # per model: smoke status and the main job's projected GPU-hours (projection + 1 h for loading and F2)
  pyc - "${ROOT}/scores" $(models) <<'PY'
import json, sys
from pathlib import Path
root, ms = Path(sys.argv[1]), sys.argv[2:]
for m in ms:
    p = root / m / "smoke" / "smoke.json"
    if not p.exists():
        print(m, "no-smoke", "nan"); continue
    s = json.loads(p.read_text())
    print(m, "passed" if s.get("pass") else "failed", f"{s['projected_gpu_hours_one_framing'] + 1.0:.2f}")
PY
}

todo() {  # models in QUEUE_ORDER whose evaluation is not finished and that carry no status marker
  local m
  for m in $(models); do
    [[ -f "${ROOT}/scores/${m}/evaluation/DONE.json" ]] && continue
    [[ -f "${ROOT}/scores/status/${m}.json" ]] && continue
    echo "${m}"
  done
}

active() {  # EXP1 job ids from jobs.txt still queued or running, except the calling job; fails if squeue fails (R5)
  local ids q
  ids=$(awk '{print $5}' "${ROOT}/jobs.txt" 2>/dev/null | grep -E '^[0-9]+$' | sort -u) || true   # no match: none
  q=$(squeue -h -u "$(id -un)" -o %i) || { echo "squeue failed" >&2; return 1; }
  q=$(grep -vx "${SLURM_JOB_ID:-none}" <<< "${q}" | sort -u) || true                              # no match: none
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

analysis_job() {  # <dependency or empty>
  local dep=()
  [[ -n "$1" ]] && dep=(--dependency=afterany:"$1")
  sub all analysis none -p "${EXP1_PART_CPU:-ice-cpu}" ${dep[@]+"${dep[@]}"} "${CODE}/pace/EXP1_analysis.sbatch"
}

used_gpuh() {  # GPU-hours used by this study: sacct ElapsedRaw summed over the GPU jobs (smoke, main) in jobs.txt
  local ids secs
  ids=$(awk '$6 ~ /^stage=(smoke|main)$/ {print $5}' "${ROOT}/jobs.txt" 2>/dev/null | sort -u | paste -sd, -)
  secs=0
  if [[ -n "${ids}" ]]; then
    secs=$(sacct -n -X -P -j "${ids}" -o ElapsedRaw) || { echo "sacct failed" >&2; return 1; }
    secs=$(awk '{s += $1} END {print s + 0}' <<< "${secs}")
  fi
  awk -v s="${secs}" -v l="${EXP1_USED_GPUH:-0}" 'BEGIN{printf "%.4f\n", s / 3600 + l}'
}

reserved_gpuh() {  # D1: unexpired time limits (TimelimitRaw minutes - ElapsedRaw) of the queued or running GPU jobs
  local act="$1" ids out
  ids=$(awk '$6 ~ /^stage=(smoke|main)$/ {print $5}' "${ROOT}/jobs.txt" 2>/dev/null | sort -u \
        | grep -xF -f <(tr ' ' '\n' <<< "${act}" | grep -E '^[0-9]+$') | paste -sd, -) || true      # no match: none
  [[ -z "${ids}" ]] && { echo 0.0000; return 0; }
  out=$(sacct -n -X -P -j "${ids}" -o TimelimitRaw,ElapsedRaw) || { echo "sacct failed" >&2; return 1; }
  awk -F'|' 'NF == 0 {next} $1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/ {bad = 1}
             {r = $1 * 60 - $2; if (r > 0) s += r} END {if (bad) exit 1; printf "%.4f\n", s / 3600}' <<< "${out}" \
    || { echo "sacct time limit not numeric" >&2; return 1; }
}

full_mode() {  # D1: main jobs for the named models (see the header)
  local m st h a budget used res left now minutes cap bound part cons exp id seen=" " ok=1 table all prev pm seed
  (( $# > 0 )) || { echo "full: name at least one model"; return 1; }
  : "${EXP1_USED_GPUH:?set EXP1_USED_GPUH: study GPU-hours outside jobs.txt, 0 if none}"
  if grep -q " stage=analysis " "${ROOT}/jobs.txt" 2>/dev/null; then echo "the analysis is already submitted: refused"; return 1; fi
  [[ ! -f "${ROOT}/analysis/metrics.json" ]] || { echo "the analysis has run: refused"; return 1; }
  a=$(active) || { echo "squeue failed: refused"; return 1; }
  all=" $(models) "
  table=$(project)
  for m in "$@"; do
    if [[ "${seen}" == *" ${m} "* ]]; then echo "${m}: named twice: refused"; ok=0; continue; fi
    seen+="${m} "
    [[ "${all}" == *" ${m} "* ]] || { echo "${m}: not in QUEUE_ORDER or not run (hardware): refused"; ok=0; continue; }
    [[ ! -f "${ROOT}/scores/${m}/evaluation/DONE.json" ]] || { echo "${m}: evaluation complete: refused"; ok=0; continue; }
    [[ ! -f "${ROOT}/scores/status/${m}.json" ]] \
      || { echo "${m}: status marker exists ($(tr -d '\n' < "${ROOT}/scores/status/${m}.json")): refused"; ok=0; continue; }
    st=$(awk -v m="${m}" '$1 == m {print $2}' <<< "${table}")
    [[ "${st}" == passed ]] || { echo "${m}: smoke ${st:-missing}: refused"; ok=0; continue; }
    prev=$(awk -v m="model=${m}" '$7 == m {print $5}' "${ROOT}/jobs.txt" 2>/dev/null | sort -u \
           | grep -xF -f <(tr ' ' '\n' <<< "${a}" | grep -E '^[0-9]+$') | paste -sd' ' -) || true   # no match: none
    [[ -z "${prev}" ]] || { echo "${m}: job(s) of this model still queued or running: ${prev}: refused"; ok=0; continue; }
    read -r part cons exp < <(gpu_of "${m}")
    seed=$(pyc "${CODE}/pace/EXP1_seed_full.py" check --root "${ROOT}/scores" --model "${m}" --params "${PARAMS}" \
           --expect "${exp}" 2>&1) || { echo "${seed}"; echo "${m}: refused"; ok=0; continue; }
    echo "${m}: model folder ${seed}"
  done
  [[ "${ok}" == 1 ]] || { echo "full: nothing submitted"; return 1; }
  budget=$(pyc -c 'import sys; from wf.research.lsq import params as PR; print(PR.load(sys.argv[1]).budget_gpuh)' "${PARAMS}")
  used=$(used_gpuh) || { echo "GPU-hours used could not be computed (sacct): refused"; return 1; }
  res=$(reserved_gpuh "${a}") || { echo "time limits of queued jobs could not be read (sacct): refused"; return 1; }
  now=$(date -u '+%FT%TZ')
  local plan=()   # all limits are computed before any submission: either every named model is submitted or none
  for m in "$@"; do
    left=$(awk -v b="${budget}" -v u="${used}" -v r="${res}" 'BEGIN{printf "%.4f\n", b - u - r}')
    if awk -v l="${left}" 'BEGIN{exit !(l < 0.25)}'; then
      echo "${m}: remainder ${left} GPU-h (used ${used}, reserved ${res}) under 15 minutes: refused"
      echo "full: nothing submitted"; return 1
    fi
    h=$(awk -v m="${m}" '$1 == m {print $3}' <<< "${table}")
    minutes=$(awk -v h="${h}" 'BEGIN{m = int((1.5 * h * 60 + 14) / 15) * 15; if (m < 60) m = 60; print m}')
    cap=$(awk -v l="${left}" 'BEGIN{print int(l * 60) - 5}')   # R6: 5 minutes for the exit trap and KillWait
    bound=0
    if (( minutes >= cap )); then minutes="${cap}"; bound=1; fi
    plan+=("${m}:${h}:${minutes}:${bound}:${left}:${res}")
    res=$(awk -v r="${res}" -v n="${minutes}" 'BEGIN{printf "%.4f\n", r + n / 60}')
  done
  for pm in "${plan[@]}"; do   # D2: a folder holding only another commit's smoke is set aside and the smoke copied
    IFS=: read -r m h minutes bound left res <<< "${pm}"
    read -r part cons exp < <(gpu_of "${m}")
    seed=$(pyc "${CODE}/pace/EXP1_seed_full.py" apply --root "${ROOT}/scores" --model "${m}" --params "${PARAMS}" \
           --expect "${exp}" 2>&1) || { echo "${seed}"; echo "${m}: fresh folder could not be prepared: nothing submitted"; return 1; }
    echo "${m}: model folder ${seed}"
  done
  for pm in "${plan[@]}"; do
    IFS=: read -r m h minutes bound left res <<< "${pm}"
    read -r part cons exp < <(gpu_of "${m}")
    SUB_BOUND="${bound}"; SUB_MODE=full
    id=$(sub "${m}" main "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" \
         --mem="$(mem_of "${m}")G" -t "$((minutes / 60)):$(printf %02d $((minutes % 60))):00" \
         "${CODE}/pace/EXP1_gpu.sbatch") || { echo "submission for ${m} failed"; return 1; }
    SUB_MODE=""
    record_step "${m}" "{\"step\": \"submitted (full, D1)\", \"job\": \"${id}\", \"projection_gpuh\": ${h}, \"limit_minutes\": ${minutes}, \"ceiling_bound\": ${bound}, \"remainder_gpuh\": ${left}, \"used_gpuh\": ${used}, \"reserved_gpuh\": ${res}, \"budget_gpuh\": ${budget}, \"time\": \"${now}\"}"
    echo "${m}: submitted ${id} (limit ${minutes} min, ceiling bound ${bound}; remainder ${left} GPU-h after used ${used} and reserved ${res})"
  done
}

record_step() {  # <model> <json>: budget/<model>.json (one line per step, appended)
  mkdir -p "${ROOT}/budget"
  echo "$2" >> "${ROOT}/budget/$1.json"
}

next_step() {  # one step of the sequential chain; $1 = model the calling job ran ("" for chain and resubmit)
  local prev="$1" budget used left m st h part cons exp minutes cap bound id now dep=() rest
  if grep -q " stage=analysis " "${ROOT}/jobs.txt" 2>/dev/null; then echo "the analysis is already submitted"; return 0; fi
  if [[ -n "${prev}" && ! -f "${ROOT}/scores/${prev}/evaluation/DONE.json" && ! -f "${ROOT}/scores/status/${prev}.json" ]]; then
    echo "CHAIN STOPPED: ${prev} ended incomplete and unmarked (crash or time limit); see EXP1_RUNBOOK.md, resubmit"
    return 1
  fi
  [[ -n "${SLURM_JOB_ID:-}" ]] && dep=(--dependency=afterany:"${SLURM_JOB_ID}")
  budget=$(pyc -c 'import sys; from wf.research.lsq import params as PR; print(PR.load(sys.argv[1]).budget_gpuh)' "${PARAMS}")
  used=$(used_gpuh) || { echo "CHAIN STOPPED: GPU-hours used could not be computed (sacct)"; return 1; }
  left=$(awk -v b="${budget}" -v u="${used}" 'BEGIN{printf "%.4f\n", b - u}')
  now=$(date -u '+%FT%TZ')
  local TODO=($(todo))
  if [[ ${#TODO[@]} -eq 0 ]]; then
    echo "no model left: analysis"
    analysis_job "${SLURM_JOB_ID:-}"; return
  fi
  local table
  table=$(project)
  if awk -v l="${left}" 'BEGIN{exit !(l < 0.25)}'; then
    for m in "${TODO[@]}"; do
      h=$(awk -v m="${m}" '$1 == m {print $3}' <<< "${table}")
      rest="{\"rule\": \"ceiling reached before submission (clarification 18)\", \"projection_gpuh\": \"${h}\", \"remainder_gpuh\": ${left}, \"used_gpuh\": ${used}, \"budget_gpuh\": ${budget}, \"time\": \"${now}\"}"
      pyc -m wf.research.lsq.params mark-not-run --params "${PARAMS}" --root "${ROOT}/scores" --model "${m}" \
        --reason budget --detail "${rest}" >/dev/null
      record_step "${m}" "{\"step\": \"marked not run (budget)\", \"detail\": ${rest}}"
      echo "${m}: not run (budget) (remainder ${left} GPU-h)"
    done
    analysis_job "${SLURM_JOB_ID:-}"; return
  fi
  m="${TODO[0]}"
  st=$(awk -v m="${m}" '$1 == m {print $2}' <<< "${table}")
  h=$(awk -v m="${m}" '$1 == m {print $3}' <<< "${table}")
  [[ "${st}" == passed ]] || { echo "CHAIN STOPPED: ${m} smoke ${st:-missing} and no status marker"; return 1; }
  minutes=$(awk -v h="${h}" 'BEGIN{m = int((1.5 * h * 60 + 14) / 15) * 15; if (m < 60) m = 60; print m}')
  cap=$(awk -v l="${left}" 'BEGIN{print int(l * 60) - 5}')   # R6: 5 minutes for the exit trap and KillWait
  bound=0
  if (( minutes >= cap )); then minutes="${cap}"; bound=1; fi
  read -r part cons exp < <(gpu_of "${m}")
  SUB_BOUND="${bound}"
  id=$(sub "${m}" main "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" \
       --mem="$(mem_of "${m}")G" -t "$((minutes / 60)):$(printf %02d $((minutes % 60))):00" ${dep[@]+"${dep[@]}"} \
       "${CODE}/pace/EXP1_gpu.sbatch") || { echo "CHAIN STOPPED: submission for ${m} failed"; return 1; }
  record_step "${m}" "{\"step\": \"submitted\", \"job\": \"${id}\", \"projection_gpuh\": ${h}, \"limit_minutes\": ${minutes}, \"ceiling_bound\": ${bound}, \"remainder_gpuh\": ${left}, \"used_gpuh\": ${used}, \"budget_gpuh\": ${budget}, \"time\": \"${now}\"}"
  echo "${m}: submitted ${id} (limit ${minutes} min, ceiling bound ${bound}; remainder ${left} GPU-h)"
}

pyc -m wf.research.lsq.params check --params "${PARAMS}" >/dev/null
pyc -m wf.research.ls.frozen --materialize "${ROOT}/items" >/dev/null   # LS items, checked against frozen.json
case "${1:?stage: smoke | project | chain | next | resubmit | analysis | full <model>...}" in
  smoke)
    a=$(active) || { echo "squeue failed: refused"; exit 1; }
    [[ -z "${a// /}" ]] || { echo "EXP1 jobs still queued or running: ${a}"; exit 1; }
    plan=(); need=0
    for m in $(models); do
      [[ -f "${ROOT}/scores/${m}/smoke/smoke.json" ]] && { echo "${m}: smoke record exists; skipped"; continue; }
      # D3: a status marker is final (e.g. "not assessable (refused: GC)"); such a model gets no new smoke
      [[ -f "${ROOT}/scores/status/${m}.json" ]] \
        && { echo "${m}: status marker exists ($(tr -d '\n' < "${ROOT}/scores/status/${m}.json")); skipped"; continue; }
      read -r part cons exp < <(gpu_of "${m}")
      mins=60; [[ "${exp}" == H100 ]] && mins=120   # large models download 55-62 GB node-local first
      plan+=("${m}:${mins}"); need=$((need + mins))
    done
    # R4: smoke counts in BUDGET_GPUH (section 14); the smoke limits must fit in the remainder, as a chain step's do
    budget=$(pyc -c 'import sys; from wf.research.lsq import params as PR; print(PR.load(sys.argv[1]).budget_gpuh)' "${PARAMS}")
    used=$(used_gpuh) || { echo "GPU-hours used could not be computed (sacct): refused"; exit 1; }
    awk -v b="${budget}" -v u="${used}" -v n="${need}" 'BEGIN{exit !(u + n / 60 <= b)}' \
      || { echo "smoke limits ${need} min + used ${used} GPU-h exceed BUDGET_GPUH ${budget}: refused"; exit 1; }
    for pm in ${plan[@]+"${plan[@]}"}; do
      m="${pm%%:*}"; mins="${pm##*:}"
      read -r part cons exp < <(gpu_of "${m}")
      sub "${m}" smoke "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
        -t "$((mins / 60)):00:00" "${CODE}/pace/EXP1_gpu.sbatch" || { echo "smoke submission for ${m} failed"; exit 1; }
    done ;;
  project)
    project ;;
  chain)
    a=$(active) || { echo "squeue failed: refused"; exit 1; }
    [[ -z "${a// /}" ]] || { echo "EXP1 jobs still queued or running: ${a}"; exit 1; }
    grep -q " stage=main " "${ROOT}/jobs.txt" 2>/dev/null && { echo "a chain was already started; use resubmit"; exit 1; }
    : "${EXP1_USED_GPUH:?set EXP1_USED_GPUH: study GPU-hours outside jobs.txt, 0 if none}"
    next_step "" ;;
  next)
    if [[ -n "${SLURM_JOB_ID:-}" ]] && awk -v j="${SLURM_JOB_ID}" '$5 == j && / mode=full / {f = 1} END {exit !f}' \
         "${ROOT}/jobs.txt" 2>/dev/null; then
      echo "per-model full job (D1): no chain step"; exit 0
    fi
    a=$(active) || { echo "CHAIN STOPPED: squeue failed"; exit 1; }
    [[ -z "${a// /}" ]] || { echo "CHAIN STOPPED: other EXP1 jobs still queued or running: ${a}"; exit 1; }
    next_step "${EXP1_PREV_MODEL:?next is called by a main job (EXP1_PREV_MODEL)}" ;;
  resubmit)
    a=$(active) || { echo "squeue failed: refused"; exit 1; }
    [[ -z "${a// /}" ]] || { echo "EXP1 jobs still queued or running: ${a}"; exit 1; }
    [[ ! -f "${ROOT}/analysis/metrics.json" ]] || { echo "the analysis has run: nothing may be resubmitted"; exit 1; }
    : "${EXP1_USED_GPUH:?set EXP1_USED_GPUH: study GPU-hours outside jobs.txt, 0 if none}"
    echo "RESUBMISSION (resumes from saved items, same GPU type; log the reason)"
    next_step "" ;;
  analysis)
    analysis_job "" ;;
  full)
    shift; full_mode "$@" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
