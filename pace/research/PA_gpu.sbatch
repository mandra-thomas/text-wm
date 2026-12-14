#!/bin/bash
#SBATCH --job-name=PA-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# PA-SB scoring (design section 10). serve2 (transformers 5.23.0); one GPU.
#   PA_MODE=smoke  PA_MODELS=a:b:c  PA_LIMIT=3     practice items, neutral line only -> smoke/<model>/
#   PA_MODE=main   PA_MODEL=tag  PA_EVAL_WORLDS=N  PA_PLAN=minimal|preferred
#                  practice (neutral line) -> practice gate (gates/practice_<tag>.json, atomic) -> evaluation scoring of
#                  the studies the gate released; a model that releases none exits 0 with nothing more scored
#   PA_MODE=reason PA_MODEL=qwen3.8-27b PA_REASON_WORLDS=N   thinking-on condition (reason.py); needs the model's
#                  practice gate to have released Study 1
# Models whose weights are not cached on ICE (Qwen3.5-9B, Qwen3.8-27B, Gemma 4 31B) are downloaded at the pinned revision
# into node-local disk and hashed against the committed manifest before loading (wave B's route A), then removed.
# Resumable: rerun the same command after a timeout; completed units are skipped, DONE.json is written only when complete.
source /storage/ice1/2/1/gmat3/research/PA/code/pace/research/PA_env.sh
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
"${PY}" -c 'import importlib.util, sys; sys.exit("kernels importable: refused" if importlib.util.find_spec("kernels") else 0)'
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LOCAL_CACHE=""
cleanup() { if [[ -n "${LOCAL_CACHE}" && -d "${LOCAL_CACHE}" ]]; then rm -rf "${LOCAL_CACHE:?}"; fi; }
trap cleanup EXIT
prepare_model() {  # sets the cache for one model; downloads node-local weights where needed
  local m="$1"
  cleanup; LOCAL_CACHE=""
  unset WF_WEIGHTS WF_WEIGHTS_RECORD HF_XET_CACHE
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  if "${PY}" -c 'import sys; from wf.research.sb.models import NODE_LOCAL; sys.exit(0 if sys.argv[1] in NODE_LOCAL else 1)' "${m}"; then
    LOCAL_CACHE="${TMPDIR:-/tmp}/pa_hf_${SLURM_JOB_ID:-local}_${m}"
    mkdir -p "${LOCAL_CACHE}"
    export HF_HUB_CACHE="${LOCAL_CACHE}" HF_XET_CACHE="${LOCAL_CACHE}/xet" WF_WEIGHTS=local
    export WF_WEIGHTS_RECORD="${PA_ROOT}/logs/prefetch_${SLURM_JOB_ID:-local}_${m}.json"
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    echo "--- downloading ${m} into ${LOCAL_CACHE} $(date)"
    "${PY}" -m wf.tools.prefetch_models "${m}" --cache "${LOCAL_CACHE}" --node-local --out "${WF_WEIGHTS_RECORD}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    echo "--- download and hash check done $(date)"
  fi
}
rc=0
case "${PA_MODE:?}" in
  smoke)
    [[ "${PA_LIMIT:-}" =~ ^[1-9][0-9]*$ ]] || { echo "smoke needs PA_LIMIT >= 1: refused"; exit 2; }
    for m in ${PA_MODELS//:/ }; do
      echo "--- smoke ${m} $(date)"
      prepare_model "${m}"
      "${PY}" -m wf.research.sb.score --model "${m}" --root "${PA_ROOT}" --stage smoke --limit "${PA_LIMIT}" || rc=1
    done
    ;;
  main)
    m="${PA_MODEL:?}"
    prepare_model "${m}"
    "${PY}" -m wf.research.sb.score --model "${m}" --root "${PA_ROOT}" --stage practice
    if gate_pass "${PA_ROOT}/gates/practice_${m}.json" pass; then
      "${PY}" -m wf.research.sb.score --model "${m}" --root "${PA_ROOT}" --stage eval \
        --eval-worlds "${PA_EVAL_WORLDS:?}" --plan "${PA_PLAN:?}" || rc=1
    else
      echo "practice gate released no study for ${m}: no evaluation unit scored (not a failure of the job)"
    fi
    ;;
  reason)
    m="${PA_MODEL:?}"
    gate_pass "${PA_ROOT}/gates/practice_${m}.json" pass_s1 || { echo "Study 1 not released for ${m}: no reasoning run"; exit 0; }
    prepare_model "${m}"
    "${PY}" -m wf.research.sb.reason --model "${m}" --root "${PA_ROOT}" --worlds "${PA_REASON_WORLDS:?}" || rc=1
    ;;
  *) echo "unknown PA_MODE ${PA_MODE}" >&2; exit 2 ;;
esac
echo "=== PA ${PA_MODE} END $(date) rc=${rc} ==="
exit ${rc}
