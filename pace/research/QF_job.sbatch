#!/bin/bash
#SBATCH --job-name=PAS-QF
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/QF/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/QF/logs/%x_%j.err
# One QF stage, set by QF_submit.sh: QF_STAGE fmt|build|sbx|gemma|nann|nann-analyse, QF_MODELS (space-separated),
# QF_LIMIT_S (the time limit in seconds). Every stage is resumable: a resubmission continues where the last job stopped.
#   fmt    SB-FMT: both formats' practice scores and gates and the format decision, per model (contrast-free)
#   build  CPU: the seven examples rebuilt and compared, the fresh worlds, the cue gate
#   sbx    SB-X for the released models: neutral line, confirmation gate, goal lines, then the analysis
#   gemma  PA-SB's frozen scorer and analysis on Gemma-4-31B: practice, gate, evaluation
#   nann   NANN: contrast-free units, gates, then the task lines, per model, then the analysis
# Exit codes: 0 finished (including "a gate released nothing"), 3 stopped cleanly before the limit (resume), else failure.
source "${QF_CODE_HINT:?set by QF_submit.sh}/pace/research/QF_env.sh"
START=$(date +%s)
STOP=$(( START + ${QF_LIMIT_S:?} - 240 ))
read -r -a MODELS <<< "${QF_MODELS:-}"
echo "=== QF ${QF_STAGE:?} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${QF_TAG} commit=$(git rev-parse HEAD) models=${MODELS[*]:-}"
"${PY_SERVE2}" -c 'from wf.research.qf import common as C; r = C.check_frozen(); print("frozen files", r); assert r["ok"]'
card() {  # <name pattern> <minimum GB> <interpreter>: refuse the wrong card before any weight is loaded
  "$3" - "$1" "$2" <<'PYEOF'
import re, sys
import torch
n, gb = torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9
print("card", n, round(gb, 1), "GB", "torch", torch.__version__)
sys.exit(0 if re.search(sys.argv[1], n) and gb >= float(sys.argv[2]) else 4)
PYEOF
}
stack2() { "${PY_SERVE2}" -c 'import torch, transformers; v = (torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'; }
rc=0
each() {  # <command with {} for the model>: run it per model; one model's failure does not stop the others
  local m r
  for m in "${MODELS[@]}"; do
    if (( $(date +%s) > STOP )); then rc=3; echo "--- stop before ${m}"; break; fi
    set +e; "$@" "${m}"; r=$?; set -e
    echo "--- ${m} exit ${r} $(date)"
    if (( r != 0 && rc != 3 )); then rc=${r}; fi
  done
}
case "${QF_STAGE}" in
  fmt)
    card 'H100|H200' 78 "${PY_SERVE2}"; stack2
    one() { "${PY_SERVE2}" -m wf.research.qf.fmt practice --root "${QF_RUNS}/sbfmt" --pa "${QF_PA}" --stop-epoch "${STOP}" --model "$1"; }
    each one ;;
  build)
    R="${QF_RUNS}/sbx"; CACHE="${TMPDIR:-/tmp}/qf_tw_${SLURM_JOB_ID:-local}"
    [[ ! -e "${R}/gates/cue_gate.json" ]] || { echo "the build is complete (cue gate exists)"; exit 0; }
    mkdir -p "${CACHE}" "${R}/items" "${R}/gates" "${R}/build_check"
    "${TWPY}" -W ignore -m wf.research.qf.items fewshot7 --cache "${CACHE}" --out "${R}/build_check/fewshot7.json"
    cmp "${R}/build_check/fewshot7.json" wf/research/qf/fewshot7.json || { echo "the examples rebuilt here differ from the committed ones: refused"; exit 3; }
    "${TWPY}" -W ignore -m wf.research.qf.items fresh --cache "${CACHE}" --out-dir "${R}/items" \
      --known "${QF_PA}/items/sb_raw_practice.jsonl" "${QF_PA}/items/sb_raw_eval.jsonl" --workers "${SLURM_CPUS_PER_TASK:-8}"
    rm -rf "${CACHE}"
    "${TWPY}" -m wf.research.sb.cues --items "${R}/items/items_eval.jsonl" --items-sha "$(cat "${R}/items/items_eval.sha256")" \
      --out "${R}/gates/cue_gate.json" ;;
  sbx)
    card 'L40S|H100|H200' 44 "${PY_SERVE2}"; stack2
    one() { "${PY_SERVE2}" -m wf.research.qf.fmt eval --root "${QF_RUNS}/sbx" --fmt-root "${QF_RUNS}/sbfmt" --stop-epoch "${STOP}" --model "$1"; }
    each one
    if (( rc == 0 )) && [[ ! -e "${QF_RUNS}/sbx/analysis/metrics.json" ]]; then
      "${PY_SERVE2}" -m wf.research.qf.fmt analyse --root "${QF_RUNS}/sbx" --fmt-root "${QF_RUNS}/sbfmt" --pa "${QF_PA}"
    fi ;;
  gemma)
    M=gemma4-31b-it; R="${QF_RUNS}/gemma"; WORLDS=200
    card 'A100-SXM4-80GB|A100 80GB|H100|H200' 78 "${PY_SERVE2}"; stack2
    "${PY_SERVE2}" -c 'import importlib.util, sys; sys.exit("kernels importable: refused" if importlib.util.find_spec("kernels") else 0)'
    "${PY_SERVE2}" -m wf.research.qf.gemma prepare --root "${R}" --pa "${QF_PA}"
    if [[ ! -e "${R}/eval/${M}/DONE.json" ]]; then
      LOCAL="${TMPDIR:-/tmp}/qf_hf_${SLURM_JOB_ID:-local}"
      trap 'rm -rf "${LOCAL:?}"' EXIT
      mkdir -p "${LOCAL}" "${R}/weights"
      export HF_HUB_CACHE="${LOCAL}" HF_XET_CACHE="${LOCAL}/xet" WF_WEIGHTS=local WF_WEIGHTS_RECORD="${R}/weights/prefetch_${SLURM_JOB_ID:-local}.json"
      unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
      "${PY_SERVE2}" -m wf.tools.prefetch_models "${M}" --cache "${LOCAL}" --node-local --out "${WF_WEIGHTS_RECORD}"
      export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      echo "--- weights downloaded and hashed $(date)"
      frozen() {  # PA-SB's frozen scorer has no clean stop of its own; it appends every score, so it can be interrupted
        local left=$(( STOP - $(date +%s) )) r
        (( left > 60 )) || return 3
        set +e; timeout --signal=INT --kill-after=60 "${left}" "${PY_SERVE2}" -m wf.research.sb.score --model "${M}" --root "${R}" "$@"; r=$?; set -e
        if (( r == 124 || r == 137 )); then return 3; fi
        return "${r}"
      }
      att() { "${PY_SERVE2}" -m wf.research.qf.gemma attention --root "${R}" --stage "$1"; }
      frozen --stage smoke --limit 2 || rc=$?
      if (( rc == 0 )); then att smoke || rc=$?; fi
      if (( rc == 0 )); then frozen --stage practice || rc=$?; fi
      if (( rc == 0 )); then att practice || rc=$?; fi
      if (( rc == 0 )); then
        if "${PY_SERVE2}" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] is True else 1)' "${R}/gates/practice_${M}.json"; then
          frozen --stage eval --eval-worlds "${WORLDS}" --plan full || rc=$?
        else
          echo "the practice gate released no study: nothing more is scored"
        fi
      fi
    fi
    if (( rc == 0 )); then "${PY_SERVE2}" -m wf.research.qf.gemma analyse --root "${R}" || rc=$?; fi ;;
  nann)
    card 'L40S|H100|H200' 44 "${PY_SERVE}"
    one() { "${PY_SERVE}" -m wf.research.qf.nann score --root "${QF_RUNS}/nann" --natcons "${QF_NATCONS}" --stop-epoch "${STOP}" --model "$1"; }
    each one
    if (( rc == 0 )) && [[ ! -e "${QF_RUNS}/nann/analysis/metrics.json" ]]; then
      "${PY_SERVE}" -m wf.research.qf.nann analyse --root "${QF_RUNS}/nann"
    fi ;;
  *) echo "unknown stage ${QF_STAGE}"; exit 2 ;;
esac
echo "=== QF ${QF_STAGE} END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
