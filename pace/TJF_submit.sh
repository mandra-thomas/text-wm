#!/usr/bin/env bash
# TJF job launch from a cluster login node, in the frozen checkout (design note
# notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md, sections 5, 12, 13 and Appendix A).
# One job per model and stage; card, partition, constraint, host memory and walls come from
# `python -m wf.research.tjf.params slurm <model>`, the node exclusion list from `... params exclude` (on every job).
#   pace/TJF_submit.sh [--dry-run] smoke [model...]        # judge smoke (I12, precision, tokenization, I5, I11, I6)
#   pace/TJF_submit.sh [--dry-run] main [model...]         # judge dev + gates + eval of TJF_POP (default A), plus K
#                                                          # continuation jobs chained on it (see below)
#   pace/TJF_submit.sh [--dry-run] audit                   # the G4 model reader (params.READER, bf16), one job
#   pace/TJF_submit.sh [--dry-run] agent-smoke [agent...]  # agent pilot smoke: first 5 games x P,F -> agents/smoke
#   pace/TJF_submit.sh [--dry-run] agent-pilot [agent...]  # agent pilot: 150 games x P,F -> agents/pilot, plus chain
#   pace/TJF_submit.sh [--dry-run] g4                      # CPU: G4 of TJF_POP from the parser and existing readers
#   pace/TJF_submit.sh [--dry-run] agent-readout smoke|pilot   # CPU: A.2 readout (pilot: and the A.3 rule)
#   pace/TJF_submit.sh project [model...]                  # projected GPU-hours and chain length per judge (no job)
#   pace/TJF_submit.sh exclude-pending                     # scontrol update ExcNodeList on pending TJF jobs
# Without names, judge modes take params.JUDGE_ORDER and agent modes params.AGENTS. --dry-run prints every sbatch line
# (with the variables set in front of it) and submits nothing, writes no jobs.txt and creates no folder.
# Skips (per model; the others proceed): a queued or running TJF job of the same kind (judge or agent) for the model;
# a judge with a refusal marker (params.refused: "not assessable (refused: ...)"; gate markers do not stop a model);
# smoke: smoke_<precision>.json exists; main: DONE_<pop>.json exists; agent-smoke: the smoke episodes exist;
# agent-pilot: every pilot episode exists. Refused (REFUSED line, nothing submitted for that model, exit 2 at the end):
# main without a passed smoke_<precision>.json; agent-pilot without a complete agent smoke.
# Precision: float32 judges; with TJF_DEVIATION_ID=TJF-D<n> set (a logged deviation) smoke and main run the 5.2 bf16
# fallback (`--bf16-fallback --deviation-id`; run.py checks that smoke_fp32.json records the I5 memory failure).
# Continuation chain (main, agent-pilot): after the first job, K more jobs, each --dependency=afterany on the previous
# one with TJF_PREV_JOB set to it. A continuation exits 0 at once when the model is done or refused, and exits 2 when
# its predecessor did not end in a clean stop at the time limit (no logs/chain/<id>.clean_stop marker), so a crash, a
# refusal or a cancel is never retried automatically. K = TJF_CHAIN if set, else
# min(params.CHAIN_MAX, ceil(1.3 h / ((W - 2) / 60 - 0.25))) with W the job wall in minutes and h the projected
# GPU-hours: the judge smoke's projected_gpu_hours, or for an agent the mean wall_seconds of its smoke episodes times
# PILOT_N_GAMES x len(VARIANTS) episodes. A failed sbatch call is reported (LAUNCH FAILED); the other models are still
# submitted; the script then exits 1.
# Required environment (no cluster path is written in this file):
#   TJF_ROOT       study folder (scores/, agents/, logs/, weights/, jobs.txt)
#   TJF_CODE       this frozen checkout (clean; HEAD at a TJF params or deviation tag; design-frozen and params tags
#                  are ancestors)
#   TJF_SERVE_ENV  python environment with the pinned stack (params.STACK_PIN) and vLLM
#   TJF_HF_CACHE   shared Hugging Face cache
#   TJF_DATA       folder with part 1's trajectories_<pop>.jsonl.gz (judge and CPU jobs)
#   TJF_GAMES      JSON list of the 150 pilot game ids (part 1 splits.pilot_games; agent jobs and the pilot readout)
# Optional: TJF_POP (A), TJF_PRES (event,full), TJF_DEVIATION_ID, TJF_CHAIN, TJF_ACCOUNT, TJF_QOS, TJF_NICE (0),
#   TJF_PART_CPU (ice-cpu).
set -euo pipefail
DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
MODE="${1:?mode: smoke | main | audit | agent-smoke | agent-pilot | g4 | agent-readout | project | exclude-pending}"
shift
ROOT="${TJF_ROOT:?}"; CODE="${TJF_CODE:?}"; SERVE="${TJF_SERVE_ENV:?}"; : "${TJF_HF_CACHE:?}"
PY="${SERVE}/bin/python"
POP="${TJF_POP:-A}"; PRES="${TJF_PRES:-event,full}"; DEV="${TJF_DEVIATION_ID:-}"
cd "${CODE}"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }
PRV() { pyc -c "import sys; from wf.research.tjf import params as PR; print($1)" "${@:2}"; }

[[ "${POP}" =~ ^(A|B)$ ]] || { echo "TJF_POP must be A or B"; exit 1; }
PREC=fp32
if [[ -n "${DEV}" ]]; then
  pyc -c 'import sys; from wf.research.tjf import params as PR; sys.exit(0 if PR.DEVIATION_ID_RE.match(sys.argv[1]) else 1)' "${DEV}" \
    || { echo "TJF_DEVIATION_ID ${DEV} is not a deviation id TJF-D<n>"; exit 1; }
  PREC=bf16
fi
EXCL="$(pyc -m wf.research.tjf.params exclude)"
TAGRE="$(PRV 'PR.RUN_TAG_RE')"
TAGPFX="$(PRV 'PR.TAG_PREFIX')"
MAIN_MIN="$(PRV 'PR.MAIN_WALL_MIN')"
CHAIN_MAX="$(PRV 'PR.CHAIN_MAX')"

case "${MODE}" in project|exclude-pending) ;; *)
  [[ -z "$(git status --porcelain)" ]] || { echo "dirty checkout: refused"; exit 1; }
  git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at a TJF params or deviation tag: refused"; exit 1; }
  for kind in design-frozen params; do
    ok=0
    for t in $(git tag -l "${TAGPFX}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
    [[ "${ok}" == 1 ]] || { echo "no TJF ${kind} tag is an ancestor of HEAD: refused"; exit 1; }
  done ;;
esac
(( DRY )) || mkdir -p "${ROOT}/logs/chain" "${ROOT}/scores" "${ROOT}/agents"
COMMON=("--nice=${TJF_NICE:-0}" "--chdir=${ROOT}" "--exclude=${EXCL}")
[[ -n "${TJF_ACCOUNT:-}" ]] && COMMON+=(-A "${TJF_ACCOUNT}")
[[ -n "${TJF_QOS:-}" ]] && COMMON+=(-q "${TJF_QOS}")

names() {  # <kind judge|agent> names...: the named models (checked) or the default order
  pyc - "$@" <<'PY'
import sys
from wf.research.tjf import params as PR
kind, named = sys.argv[1], sys.argv[2:]
allowed = PR.JUDGE_ORDER if kind == "judge" else PR.AGENTS
bad = [m for m in named if m not in allowed]
if bad:
    raise SystemExit(f"not TJF {kind}s: {bad}")
print(" ".join(named or allowed))
PY
}

sub() {  # <model> <stage> <expect> sbatch-args... ; prints the job id; logs it in jobs.txt
  local model="$1" stage="$2" expect="$3" id tags
  shift 3
  local vars=(TJF_ROOT="${ROOT}" TJF_CODE="${CODE}" TJF_SERVE_ENV="${SERVE}" TJF_HF_CACHE="${TJF_HF_CACHE}"
              TJF_DATA="${TJF_DATA:-}" TJF_GAMES="${TJF_GAMES:-}" TJF_MODEL="${model}" TJF_STAGE="${stage}"
              TJF_POP="${POP}" TJF_PRES="${PRES}" TJF_EXPECT_GPU="${expect}" TJF_PREV_JOB="${PREV:-}"
              TJF_DEVIATION_ID="${DEV}" TJF_AGENT_SET="${AGENT_SET:-}")
  if (( DRY )); then
    printf 'DRY-RUN:'; printf ' %q' "${vars[@]}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@"; printf '\n'
    # sub runs in a command substitution, so no counter survives: a dry id is DRY1 per model, then one more per link
    echo "DRY$(( ${PREV:+${PREV#DRY}} + 1 ))"
    return 0
  fi
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       "${vars[@]}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  tags=$(git tag --points-at HEAD | grep -E "${TAGRE}" | paste -sd, - || true)
  echo "$(date '+%F %T') ${tags:--} $(git rev-parse --short HEAD) ${id} stage=${stage} model=${model} prev=${PREV:--} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
# sub prints the DRY-RUN line and the id on two lines; callers take the last line as the id and show the rest
launch() { local out; out=$(sub "$@") || return 1; sed '$d' <<< "${out}" >&2; tail -n 1 <<< "${out}"; }

active() {  # <state filter or ""> <model or ""> <kind judge|agent|"">: TJF job ids of jobs.txt queued or running
  local ids q
  ids=$(awk -v m="${2:-}" -v k="${3:-}" '(m == "" || $7 == "model=" m) &&
         (k == "" || (k == "agent") == ($6 ~ /^stage=agent-/)) {print $5}' "${ROOT}/jobs.txt" 2>/dev/null \
        | grep -E '^[0-9]+$' | sort -u) || true
  q=$(squeue -h -u "$(id -un)" ${1:+-t "$1"} -o %i) || { echo "squeue failed" >&2; return 1; }
  q=$(sort -u <<< "${q}")
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

smoke_h() {  # <model>: "passed <h>" | "failed nan" | "no-smoke nan" from scores/<model>/smoke/smoke_<prec>.json
  pyc - "${ROOT}/scores/$1/smoke/smoke_${PREC}.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("no-smoke nan"); raise SystemExit
s = json.loads(p.read_text())
print("passed" if s.get("pass") else "failed", s.get("projected_gpu_hours", "nan") if s.get("pass") else "nan")
PY
}

agent_state() {  # <set smoke|pilot> <agent>: "<episodes saved> <episodes needed> <mean wall_seconds or nan>"
  pyc - "${ROOT}/agents/$1/$2/episodes.jsonl" "$1" "${TJF_GAMES:-}" <<'PY'
import json, sys
from pathlib import Path
from wf.research.tjf import params as PR
from wf.research.tjf.agent import read_episodes
p, which, games = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
eps = read_episodes(p) if p.exists() else []
n = PR.PILOT_SMOKE_GAMES if which == "smoke" else PR.PILOT_N_GAMES
w = [e["wall_seconds"] for e in eps]
print(len({e["key"] for e in eps}), n * len(PR.VARIANTS), sum(w) / len(w) if w else "nan")
PY
}

chain_k() {  # <hours> <wall minutes>
  if [[ -n "${TJF_CHAIN:-}" ]]; then
    [[ "${TJF_CHAIN}" =~ ^[0-9]+$ ]] || { echo "TJF_CHAIN must be a whole number" >&2; return 1; }
    echo "${TJF_CHAIN}"; return 0
  fi
  pyc -c 'import math, sys; h, w, c = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); assert h == h, "no projection"
print(min(c, math.ceil(1.3 * h / ((w - 2) / 60 - 0.25))))' "$1" "$2" "${CHAIN_MAX}"
}

minutes() { local h m s; IFS=: read -r h m s <<< "$1"; echo $((10#$h * 60 + 10#$m)); }
hhmmss() { printf '%02d:%02d:00' $(($1 / 60)) $(($1 % 60)); }

submit_one() {  # <model> <stage> <wall HH:MM:SS> <script> <continuations K, or 0>
  local m="$1" stage="$2" wall="$3" script="$4" k="$5" part cons mem gmin sw aw dev id i
  read -r part cons mem gmin sw aw dev < <(pyc -m wf.research.tjf.params slurm "${m}")
  local args=(-p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="${mem}G" -t "${wall}"
              --job-name="TJF-${stage}" --comment="TJF ${stage} ${m}")
  PREV=""
  if ! id=$(launch "${m}" "${stage}" "${dev}" "${args[@]}" "${CODE}/pace/${script}"); then
    echo "LAUNCH FAILED ${m}: ${stage} job not submitted; the other models proceed"; return 1
  fi
  echo "${m}: submitted ${stage} ${id} (limit ${wall}, ${dev})"
  for ((i = 1; i <= k; i++)); do
    PREV="${id}"
    if ! id=$(launch "${m}" "${stage}" "${dev}" "${args[@]}" --dependency="afterany:${PREV}" "${CODE}/pace/${script}"); then
      echo "LAUNCH FAILED ${m}: continuation ${i} of ${k} (after ${PREV}) not submitted"; PREV=""; return 1
    fi
    echo "${m}: continuation ${i}/${k} ${id} after ${PREV}"
  done
  PREV=""
}

lrc=0; refused=0
case "${MODE}" in
  smoke|main)
    : "${TJF_DATA:?TJF_DATA (part 1 trajectories folder) is required for judge jobs}"
    ms=$(names judge "$@") || exit 1
    for m in ${ms}; do
      if pyc -c 'import sys; from pathlib import Path; from wf.research.tjf import params as PR; sys.exit(0 if PR.refused(Path(sys.argv[1]), sys.argv[2]) else 1)' "${ROOT}/scores" "${m}"; then
        echo "${m}: refusal marker exists (not assessable, refused); skipped"; continue
      fi
      a=$(active "" "${m}" judge) || { echo "squeue failed: refused"; exit 1; }
      [[ -z "${a// /}" ]] || { echo "${m}: TJF judge job(s) ${a}queued or running; skipped"; continue; }
      read -r _ _ _ _ sw _ _ < <(pyc -m wf.research.tjf.params slurm "${m}")
      read -r st h < <(smoke_h "${m}")
      if [[ "${MODE}" == smoke ]]; then
        [[ "${st}" == no-smoke ]] || { echo "${m}: smoke_${PREC}.json exists (${st}); skipped"; continue; }
        submit_one "${m}" smoke "${sw}" TJF_gpu.sbatch 0 || lrc=1
      else
        [[ -f "${ROOT}/scores/${m}/DONE_${POP}.json" ]] && { echo "${m}: DONE_${POP}.json exists; skipped"; continue; }
        if [[ "${st}" != passed ]]; then
          echo "REFUSED ${m}: smoke_${PREC}.json ${st}; main not submitted, the other models proceed"; refused=1; continue
        fi
        k=$(chain_k "${h}" "${MAIN_MIN}") || { echo "LAUNCH FAILED ${m}: chain length unknown"; lrc=1; continue; }
        submit_one "${m}" main "$(hhmmss "${MAIN_MIN}")" TJF_gpu.sbatch "${k}" || lrc=1
      fi
    done ;;
  audit)
    : "${TJF_DATA:?TJF_DATA (part 1 trajectories folder) is required for judge jobs}"
    m="$(PRV 'PR.READER')"
    a=$(active "" "${m}" judge) || { echo "squeue failed: refused"; exit 1; }
    if [[ -n "${a// /}" ]]; then echo "${m}: TJF judge job(s) ${a}queued or running; skipped"
    else submit_one "${m}" audit "$(hhmmss "${MAIN_MIN}")" TJF_gpu.sbatch 0 || lrc=1; fi ;;
  agent-smoke|agent-pilot)
    : "${TJF_GAMES:?TJF_GAMES (the pilot games file) is required for agent jobs}"
    ms=$(names agent "$@") || exit 1
    for m in ${ms}; do
      a=$(active "" "${m}" agent) || { echo "squeue failed: refused"; exit 1; }
      [[ -z "${a// /}" ]] || { echo "${m}: TJF agent job(s) ${a}queued or running; skipped"; continue; }
      read -r _ _ _ _ _ aw _ < <(pyc -m wf.research.tjf.params slurm "${m}")
      read -r sn sneed sw < <(agent_state smoke "${m}")
      if [[ "${MODE}" == agent-smoke ]]; then
        (( sn < sneed )) || { echo "${m}: agent smoke complete (${sn} episodes); skipped"; continue; }
        submit_one "${m}" agent-smoke "${aw}" TJF_agent.sbatch 0 || lrc=1
      else
        read -r pn pneed _ < <(agent_state pilot "${m}")
        (( pn < pneed )) || { echo "${m}: agent pilot complete (${pn} episodes); skipped"; continue; }
        if (( sn < sneed )); then
          echo "REFUSED ${m}: agent smoke incomplete (${sn}/${sneed}); pilot not submitted, the other agents proceed"
          refused=1; continue
        fi
        h=$(pyc -c 'import sys; from wf.research.tjf import params as PR; print(float(sys.argv[1]) * PR.PILOT_N_GAMES * len(PR.VARIANTS) / 3600)' "${sw}")
        k=$(chain_k "${h}" "$(minutes "${aw}")") || { echo "LAUNCH FAILED ${m}: chain length unknown"; lrc=1; continue; }
        submit_one "${m}" agent-pilot "${aw}" TJF_agent.sbatch "${k}" || lrc=1
      fi
    done ;;
  g4|agent-readout)
    [[ "${MODE}" == g4 ]] && : "${TJF_DATA:?TJF_DATA is required for g4}"
    AGENT_SET=""
    if [[ "${MODE}" == agent-readout ]]; then
      AGENT_SET="${1:?agent-readout smoke|pilot}"; [[ "${AGENT_SET}" =~ ^(smoke|pilot)$ ]] || { echo "smoke|pilot"; exit 1; }
    fi
    PREV=""
    if id=$(launch "${MODE}" "${MODE}" none -p "${TJF_PART_CPU:-ice-cpu}" --mem=16G -t 01:00:00 \
              --job-name="TJF-${MODE}" --comment="TJF ${MODE} ${POP}${AGENT_SET:+ ${AGENT_SET}}" "${CODE}/pace/TJF_cpu.sbatch"); then
      echo "${MODE}: submitted ${id}"
    else echo "LAUNCH FAILED ${MODE}"; lrc=1; fi ;;
  project)
    echo "model smoke_${PREC} projected_gpu_hours continuation_jobs_at_${MAIN_MIN}_min"
    ms=$(names judge "$@") || exit 1
    for m in ${ms}; do
      read -r st h < <(smoke_h "${m}")
      k=nan; [[ "${st}" == passed ]] && k=$(chain_k "${h}" "${MAIN_MIN}")
      echo "${m} ${st} ${h} ${k}"
    done ;;
  exclude-pending)
    pend=$(active PD "" "") || { echo "squeue failed: refused"; exit 1; }
    for id in ${pend}; do
      if (( DRY )); then echo "DRY-RUN: scontrol update JobId=${id} ExcNodeList=${EXCL}"; continue; fi
      scontrol update JobId="${id}" ExcNodeList="${EXCL}" && echo "${id}: ExcNodeList=${EXCL}"
    done
    [[ -n "${pend// /}" ]] || echo "no pending TJF job" ;;
  *) echo "unknown mode ${MODE}"; exit 1 ;;
esac
(( lrc == 0 )) || { echo "LAUNCH FAILED: at least one sbatch call failed (see above); exit 1"; exit 1; }
(( refused == 0 )) || { echo "REFUSED: at least one model was not submitted (see the REFUSED lines above); exit 2"; exit 2; }
