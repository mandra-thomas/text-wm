#!/bin/bash
#SBATCH --job-name=LS-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --output=logs/LS_gpu_%j.out
#SBATCH --error=logs/LS_gpu_%j.err
#
# LS (Paper A, studies 3 and 5; notes/research/paperA_legit_semantic_design.md): ONE model per job, submitted by
# pace/LS_submit.sh only (it sets --time, --mem, --constraint, --deadline, --nice and the environment below).
#   LS_ROOT  study folder on ICE (items/, practice/, gates/, evaluation/, think/, logs/)
#   LS_CODE  frozen checkout (at a research-paperA-legit-semantic-frozen-* or -deviation-* tag, clean)
#   LS_MODEL roster tag (wf/research/ls/models.py); LS_PLAN minimal|preferred|expanded
#   LS_STAGE main (default) or smoke
# Stages of a main job, each resumable (per-item appends) with an atomic DONE.json marker:
#   1 node-local weights for the stronger models (download, free-space check, SHA-256 against the manifest);
#   2 practice partition (neutral line and label arm only) -> practice/<model>/DONE.json;
#   3 practice gate (CPU, in the job) -> gates/<model>.json, written atomically BEFORE any evaluation prompt;
#   4 evaluation partition, only if the gate's "evaluate" is true -> evaluation/<model>/DONE.json;
#   5 the reasoning condition (expanded plan, Qwen3.8-27B only) runs as its own job (LS_STAGE=think_<plan>,
#     afterany the model's main job) -> think/<model>/DONE.json.
# A rerun of the same command after a timeout resumes from the saved items; finished stages are skipped.
set -euo pipefail
ROOT="${LS_ROOT:?}"; CODE="${LS_CODE:?}"; MODEL="${LS_MODEL:?}"; PLAN="${LS_PLAN:?}"; STAGE="${LS_STAGE:-main}"
cd "${CODE}"
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-legit-semantic-(frozen|deviation)-' \
  || { echo "not at an LS freeze or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
export PYTHONPATH="${CODE}"
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.ls.frozen --check "${ROOT}/items"
plan_info() {  # <model> -> "weights n_eval think" for this plan; refuses a model outside the plan
  python - "$1" "${PLAN}" <<'PY'
import sys
from wf.research.ls.frozen import PLANS
from wf.research.ls.models import ROSTER, THINK_MODELS
m, p = sys.argv[1], sys.argv[2]
plan = PLANS[p]
if m not in plan["models"]:
    sys.exit(f"{m} is not in plan {p}")
print(ROSTER[m].weights, plan["n_eval"], int(plan["think"] and m in THINK_MODELS))
PY
}
LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model> <weights>: node-local download for "local", else the shared cache; sets HF_HUB_CACHE
  cleanup
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
  if [[ "$2" == "local" ]]; then
    LOCAL="${TMPDIR:-/tmp}/ls_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" "${ROOT}/weights" || return 1
    echo "=== weights: download $1 into ${LOCAL} $(date) ==="
    HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "$1" --cache "${LOCAL}" \
      --out "${ROOT}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1   # explicit: set -e is off under "||"
    echo "=== weights verified $(date) ==="
    export HF_HUB_CACHE="${LOCAL}"
  fi
  export HF_HUB_OFFLINE=1
}
echo "=== LS ${STAGE} ${MODEL} plan=${PLAN} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

if [[ "${STAGE}" == smoke* ]]; then  # contrast-blind timing smoke: several models in one job, in the order given
  rc=0
  for m in ${MODEL//:/ }; do
    read -r W _ _ < <(plan_info "${m}") || { rc=1; continue; }
    weights "${m}" "${W}" || { rc=1; continue; }
    python -m wf.research.ls.score --model "${m}" --partition smoke --root "${ROOT}" || rc=1
    cleanup
  done
  echo "=== LS smoke END $(date) rc=${rc} ==="
  exit ${rc}
fi

read -r WEIGHTS N_EVAL THINK < <(plan_info "${MODEL}")
weights "${MODEL}" "${WEIGHTS}"

if [[ "${STAGE}" == think* ]]; then  # the reasoning condition, its own job (expanded plan; review finding 5)
  # LS-D1: LS_THINK_EXTRA=1 (set only by LS_submit.sh add) runs it as a descriptive extra outside the plan
  [[ "${THINK}" == "1" || ( "${LS_THINK_EXTRA:-}" == "1" && "${MODEL}" == "qwen3.8-27b" ) ]] \
    || { echo "the reasoning condition is not part of plan ${PLAN} for ${MODEL}: refused"; exit 2; }
  python -m wf.research.ls.think --model "${MODEL}" --root "${ROOT}"
  echo "=== LS think ${MODEL} END $(date) ==="
  exit 0
fi
python -m wf.research.ls.score --model "${MODEL}" --partition practice --root "${ROOT}"
if [[ ! -f "${ROOT}/gates/${MODEL}.json" ]]; then
  python -m wf.research.ls.gate --model "${MODEL}" --root "${ROOT}"
fi
EVAL=$(python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["evaluate"]))' "${ROOT}/gates/${MODEL}.json")
if [[ "${EVAL}" != "1" ]]; then
  echo "=== practice gate not passed for ${MODEL}: evaluation not scored (not assessable, competence) ==="
  exit 0
fi
python -m wf.research.ls.score --model "${MODEL}" --partition evaluation --root "${ROOT}" --n "${N_EVAL}"
echo "=== LS ${MODEL} END $(date) ==="
