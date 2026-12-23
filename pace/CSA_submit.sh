#!/usr/bin/env bash
# CSA job launch from a cluster login node, in the tagged checkout. One GPU job per model and stage, one GPU type per
# model by explicit constraint: L40S for qwen3-8b and qwen3.5-9b, H100 80 GB for gemma4-31b-it (the scorer refuses
# any other card). Each model is submitted on its own: no job waits for another model's job. Every sbatch call carries
# --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0 (both nodes with uncorrectable ECC errors; always, EXCLUDE_NODES only
# adds nodes to them) as an argument (SBATCH_EXCLUDE does not reach sbatch); exclude-pending applies the same list to
# queued jobs. (atl1-1-02-003-31-0, the third node with ECC errors in the project's records, is in ice-bw-gpu and
# ice-bw-cpu only, not in ice-gpu or coc-gpu: checked with sinfo on 23 Dec.)
#   pace/CSA_submit.sh smoke [model...]   # smoke jobs (GT, 2 dev families with G3, timing); default QUEUE_ORDER
#   pace/CSA_submit.sh project            # raw projected scoring GPU-hours per model from the smoke records (no job)
#   pace/CSA_submit.sh main [model...]    # main jobs (dev, gates.json, confirmatory); also resumes after a clean stop
#                                         # (smoke likewise resumes a smoke that stopped before smoke.json)
#   pace/CSA_submit.sh exclude-pending    # scontrol update ExcNodeList on every pending CSA job of jobs.txt
#   pace/CSA_submit.sh analysis           # the primary frozen analysis (CPU job, pace/CSA_analysis.sbatch) into
#                                         # RUN/CSA_analysis, on every model not incomplete when the job runs
#   pace/CSA_submit.sh analysis model...  # an addendum for models finished later: RUN/CSA_analysis_addendum_<models>,
#                                         # identical analysis code (checked against the primary metrics.json), no pooling
# A model is skipped (no model named) or refused (named) when it is "not run (hardware)" under CARD_80GB = none, when
# it has a status marker in scores/status/ ("not run (access)" or "not assessable (refused: ...)"), or when a CSA job
# of the same model is still queued or running. smoke skips a model whose smoke record exists; main skips a model
# whose conf/DONE.json exists and refuses one without a passed smoke.
# Main time limit: 1.5 x (smoke projection + 0.35 h loading and overhead), rounded up to 15 min, at least 60 min;
# a job that reaches it stops cleanly between families and `main <model>` resumes it.
# Required environment (no cluster path is written in this file):
#   CSA_ROOT, CSA_CODE, CSA_SERVE_ENV, CSA_HF_CACHE   as in pace/CSA_gpu.sbatch
# Optional: EXCLUDE_NODES (extra nodes, added to the two above), CSA_ACCOUNT, CSA_QOS, CSA_NICE (default 0), CSA_PART_L40S (default "coc-gpu,ice-gpu"),
#   CSA_PART_H100 (default "ice-gpu"), CSA_PART_CPU (default "ice-cpu").
set -euo pipefail
ROOT="${CSA_ROOT:?}"; CODE="${CSA_CODE:?}"; SERVE="${CSA_SERVE_ENV:?}"; : "${CSA_HF_CACHE:?}"
PY="${SERVE}/bin/python"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/CSA_parameters.md"
ECC_NODES="atl1-1-03-004-21-0,atl1-1-03-004-23-0"   # always excluded; EXCLUDE_NODES adds to them, never replaces
EXCL="${ECC_NODES}${EXCLUDE_NODES:+,${EXCLUDE_NODES}}"
MODE="${1:?mode: smoke | project | main | exclude-pending | analysis}"
shift
NAMED=("$@")
cd "${CODE}"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }

TAGP='research-CSA-competing-sources'
case "${MODE}" in
  smoke) TAGRE="^${TAGP}-(smoke|params|deviation)-" ;;
  *) TAGRE="^${TAGP}-(params|deviation)-" ;;
esac
git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at a CSA tag for ${MODE} (${TAGRE})"; exit 1; }
if [[ "${MODE}" == main || "${MODE}" == analysis ]]; then
  for kind in design-frozen params; do
    ok=0
    for t in $(git tag -l "${TAGP}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
    [[ "${ok}" == 1 ]] || { echo "no CSA ${kind} tag is an ancestor of HEAD"; exit 1; }
  done
fi
[[ "$(git status --porcelain | wc -l | tr -d ' ')" == 0 ]] || { echo "dirty checkout"; exit 1; }
git ls-files --error-unmatch "${PARAMS}" >/dev/null 2>&1 || { echo "the addendum is not committed"; exit 1; }
mkdir -p "${ROOT}/logs" "${ROOT}/scores"
COMMON=("--nice=${CSA_NICE:-0}" "--chdir=${ROOT}" "--exclude=${EXCL}")
[[ -n "${CSA_ACCOUNT:-}" ]] && COMMON+=(-A "${CSA_ACCOUNT}")
[[ -n "${CSA_QOS:-}" ]] && COMMON+=(-q "${CSA_QOS}")

blocked() {  # <model>: prints why the model is never submitted (empty if it may be)
  pyc - "${PARAMS}" "${ROOT}/scores" "$1" <<'PY'
import sys
from pathlib import Path
from wf.research.csa import params as PR
p, root, m = PR.load(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if m not in PR.MODELS:
    print(f"not a CSA model {PR.MODELS}")
elif m in p.not_run_hardware():
    print("not run (hardware)")
else:
    rec = PR.status_record(root, m)
    if rec is not None:
        print(f"status marker: {rec['status']}")
PY
}

queue_order() { pyc -c 'import sys; from wf.research.csa import params as PR; print(" ".join(PR.load(sys.argv[1]).queue_order))' "${PARAMS}"; }

gpu_of() {  # <model> -> "partition constraint expect"
  case "$1" in
    gemma4-31b-it) echo "${CSA_PART_H100:-ice-gpu} gpu-h100 H100" ;;
    qwen3-8b|qwen3.5-9b) echo "${CSA_PART_L40S:-coc-gpu,ice-gpu} gpu-l40s L40S" ;;
    *) echo "unknown model $1" >&2; return 1 ;;
  esac
}

mem_of() { pyc -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].mem_gb)' "$1"; }

sub() {  # <model> <stage> <expect> sbatch-args... ; prints the job id; logs it in jobs.txt
  local model="$1" stage="$2" expect="$3" id
  shift 3
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u WF_CSA_TEST -u PYTHONPATH \
       -u HF_HUB_CACHE -u TRANSFORMERS_CACHE CSA_ROOT="${ROOT}" CSA_CODE="${CODE}" CSA_SERVE_ENV="${SERVE}" \
       CSA_HF_CACHE="${CSA_HF_CACHE}" CSA_MODEL="${model}" CSA_STAGE="${stage}" CSA_EXPECT_GPU="${expect}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git tag --points-at HEAD | grep -E "${TAGRE}" | paste -sd, -) $(git rev-parse --short HEAD) ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

project() {  # per model: smoke status, raw projected scoring GPU-hours (no multiplier, no loading)
  pyc - "${ROOT}/scores" "$@" <<'PY'
import json, sys
from pathlib import Path
root, ms = Path(sys.argv[1]), sys.argv[2:]
for m in ms:
    p = root / m / "smoke" / "smoke.json"
    if not p.exists():
        print(m, "no-smoke", "nan"); continue
    s = json.loads(p.read_text())
    print(m, "passed" if s.get("pass") else "failed", f"{s['projected_scoring_gpu_hours']:.3f}")
PY
}

active() {  # CSA job ids from jobs.txt still queued or running ($1 = model or "", $2 = squeue state filter)
  local ids q
  ids=$(awk -v m="model=$1" '$5 ~ /^[0-9]+$/ && (m == "model=" || $7 == m) {print $5}' "${ROOT}/jobs.txt" 2>/dev/null \
        | sort -u) || true
  q=$(squeue -h -u "$(id -un)" ${2:+-t "$2"} -o %i) || { echo "squeue failed" >&2; return 1; }
  q=$(sort -u <<< "${q}")
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

select_models() {  # named models (refused if blocked) or QUEUE_ORDER (blocked ones skipped); prints the list
  local m why list=() named=0
  if [[ ${#NAMED[@]} -gt 0 ]]; then named=1; list=("${NAMED[@]}"); else read -r -a list < <(queue_order); fi
  for m in "${list[@]}"; do
    why=$(blocked "${m}") || { echo "status check for ${m} failed" >&2; return 1; }
    if [[ -n "${why}" ]]; then
      if (( named )); then echo "${m}: ${why}: refused" >&2; return 1; fi
      echo "${m}: ${why}; skipped" >&2; continue
    fi
    a=$(active "${m}") || { echo "squeue failed: refused" >&2; return 1; }
    if [[ -n "${a// /}" ]]; then
      if (( named )); then echo "${m}: CSA job(s) ${a}still queued or running: refused" >&2; return 1; fi
      echo "${m}: CSA job(s) ${a}still queued or running; skipped" >&2; continue
    fi
    echo "${m}"
  done
}

pyc -m wf.research.csa.params check "${PARAMS}" >/dev/null
case "${MODE}" in
  smoke)
    sel=$(select_models) || exit 1
    for m in ${sel}; do
      [[ -f "${ROOT}/scores/${m}/smoke/smoke.json" ]] && { echo "${m}: smoke record exists; skipped"; continue; }
      read -r part cons exp < <(gpu_of "${m}")
      mins=60; [[ "${exp}" == H100 ]] && mins=120
      id=$(sub "${m}" smoke "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
           -t "$((mins / 60)):00:00" "${CODE}/pace/CSA_gpu.sbatch") || { echo "smoke job launch for ${m} failed"; exit 1; }
      echo "${m}: smoke submitted ${id} (limit ${mins} min)"
    done ;;
  project)
    project $(queue_order) ;;
  main)
    sel=$(select_models) || exit 1
    table=$(project ${sel})
    for m in ${sel}; do
      [[ -f "${ROOT}/scores/${m}/conf/DONE.json" ]] && { echo "${m}: confirmatory DONE.json exists; skipped"; continue; }
      st=$(awk -v m="${m}" '$1 == m {print $2}' <<< "${table}")
      [[ "${st}" == passed ]] || { echo "${m}: smoke ${st:-missing}: refused"; exit 1; }
      h=$(awk -v m="${m}" '$1 == m {print $3}' <<< "${table}")
      mins=$(awk -v h="${h}" 'BEGIN{m = int((1.5 * (h + 0.35) * 60 + 14) / 15) * 15; if (m < 60) m = 60; print m}')
      read -r part cons exp < <(gpu_of "${m}")
      id=$(sub "${m}" main "${exp}" -p "${part}" --gres=gpu:1 --constraint="${cons}" --mem="$(mem_of "${m}")G" \
           -t "$((mins / 60)):$(printf %02d $((mins % 60))):00" "${CODE}/pace/CSA_gpu.sbatch") \
        || { echo "main job launch for ${m} failed"; exit 1; }
      echo "${m}: main submitted ${id} (limit ${mins} min)"
    done ;;
  exclude-pending)
    pend=$(active "" PD) || { echo "squeue failed: refused"; exit 1; }
    for id in ${pend}; do
      scontrol update JobId="${id}" ExcNodeList="${EXCL}" && echo "${id}: ExcNodeList=${EXCL}"
    done
    [[ -n "${pend// /}" ]] || echo "no pending CSA job" ;;
  analysis)
    if [[ ${#NAMED[@]} -eq 0 ]]; then
      OUTDIR="${ROOT}/CSA_analysis"; PRIM=""; MLIST=""
    else
      for m in "${NAMED[@]}"; do
        pyc -c 'import sys; from wf.research.csa import params as PR; sys.exit(sys.argv[1] not in PR.MODELS)' "${m}" \
          || { echo "${m}: not a CSA model: refused"; exit 1; }
      done
      OUTDIR="${ROOT}/CSA_analysis_addendum_$(IFS=_; echo "${NAMED[*]}")"; PRIM="${ROOT}/CSA_analysis/metrics.json"
      MLIST="${NAMED[*]}"
      [[ -f "${PRIM}" ]] || { echo "no primary analysis (${PRIM}): an addendum follows the primary: refused"; exit 1; }
    fi
    [[ ! -f "${OUTDIR}/metrics.json" ]] || { echo "${OUTDIR}/metrics.json exists: refused"; exit 1; }
    tagm="analysis/$(basename "${OUTDIR}")"
    a=$(active "${tagm}") || { echo "squeue failed: refused"; exit 1; }
    [[ -z "${a// /}" ]] || { echo "${tagm}: CSA job(s) ${a}still queued or running: refused"; exit 1; }
    id=$(CSA_OUT="${OUTDIR}" CSA_PRIMARY="${PRIM}" CSA_MODELS="${MLIST}" \
         sub "${tagm}" analysis none -p "${CSA_PART_CPU:-ice-cpu}" "${CODE}/pace/CSA_analysis.sbatch") \
      || { echo "analysis job launch failed"; exit 1; }
    echo "${tagm}: analysis submitted ${id}" ;;
  *) echo "unknown mode ${MODE}"; exit 1 ;;
esac
