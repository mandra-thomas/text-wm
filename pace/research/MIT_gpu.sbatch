#!/bin/bash
#SBATCH --job-name=MIT-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#
# MIT (Paper A inference-time selective mitigation; notes/research/paperA_mitigation_design.md). Submitted only by
# pace/research/MIT_submit.sh, which sets --time, --mem, --constraint, --deadline, --nice, the output files and:
#   MIT_CODE   the immutable per-tag execution directory /storage/ice1/2/1/gmat3/research/MIT/exec/<tag>
#   MIT_ROOT   /storage/ice1/2/1/gmat3/research/MIT/runs (items, practice, gates, eval, smoke, analysis_<plan>)
#   MIT_STAGE  smoke | main;  MIT_PLAN minimal|preferred|expanded;  MIT_MODELS a:b (one pack, run in this order)
#   MIT_FINAL  1 after the one resubmission (the analysis at the end is then final once no other job of the plan
#              is running: running/<job>.json markers)
#   MIT_LIMIT_MIN  the job's time limit in minutes (for its running marker)
# Per model (main): node-local weights for the stronger models (LS's mechanism: free-space check, SHA-256 against the
# committed manifest); the frozen studies' practice gates imported if they exist for the same practice items, else
# LS's and PA-SB's practice partitions scored with their frozen code and their gates written; then MIT on LS, then
# MIT on PA-SB (each: generation gate on practice, evaluation units appended one by one, DONE.json atomically).
# Every stage is resumable; a rerun skips finished work. At the end the plan's analysis runs under a lock: it writes
# PENDING.json while any model of the plan is unfinished and the metrics once when all are finished.
set -euo pipefail
CODE="${MIT_CODE:?}"; ROOT="${MIT_ROOT:?}"; STAGE="${MIT_STAGE:?}"; PLAN="${MIT_PLAN:?}"; MODELS="${MIT_MODELS:?}"
BASE=/storage/ice1/2/1/gmat3/research/MIT
cd "${CODE}"
TAG="$(git describe --exact-match --tags HEAD)" || { echo "HEAD carries no tag: refused"; exit 2; }
[[ "${TAG}" =~ ^research-paperA-mitigation-(frozen|deviation)- ]] || { echo "not an MIT tag (${TAG}): refused"; exit 2; }
[[ "$(pwd -P)" == "${BASE}/exec/${TAG}" ]] || { echo "not the per-tag execution directory of ${TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "the execution directory is not clean: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE WF_WEIGHTS WF_WEIGHTS_RECORD; do
  [[ -z "${!v:-}" ]] || { echo "${v} is set: refused"; exit 2; }
done
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache XDG_CACHE_HOME="${ROOT}/.cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -c 'import importlib.util, sys; sys.exit("kernels importable: refused" if importlib.util.find_spec("kernels") else 0)'
python -m wf.research.mit.frozen --check
echo "=== MIT ${STAGE} plan=${PLAN} models=${MODELS} START $(date) host=$(hostname) tag=${TAG} commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
# a running marker (plan, models, latest possible end) lets the final analysis wait for the plan's other jobs
MARK="${ROOT}/running/${SLURM_JOB_ID:-local}.json"
mkdir -p "${ROOT}/running"
printf '{"job": "%s", "plan": "%s", "models": "%s", "end_epoch": %d}\n' "${SLURM_JOB_ID:-local}" "${PLAN}" "${MODELS}" \
  "$(( $(date +%s) + 60 * ${MIT_LIMIT_MIN:-1440} ))" > "${MARK}"
finish() { cleanup; rm -f "${MARK}"; }
trap finish EXIT
weights() {  # <model>: node-local download (LS's mechanism) for the stronger models, else the shared cache
  cleanup
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
  local w
  w=$(python -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")
  if [[ "${w}" == "local" ]]; then
    LOCAL="${TMPDIR:-/tmp}/mit_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" "${ROOT}/weights" || return 1
    echo "--- weights: download $1 into ${LOCAL} $(date)"
    HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "$1" --cache "${LOCAL}" \
      --out "${ROOT}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
    export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}"
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
plan_n() {  # <model> -> "n_ls n_sb" of this plan
  python -c 'import sys; from wf.research.mit.frozen import PLANS; print(*PLANS[sys.argv[2]]["models"][sys.argv[1]])' "$1" "${PLAN}"
}

rc=0
for m in ${MODELS//:/ }; do
  echo "=== ${m} $(date) ==="
  if ! weights "${m}"; then echo "weights for ${m} failed"; rc=1; continue; fi
  if [[ "${STAGE}" == "smoke" ]]; then
    python -m wf.research.mit.run --platform ls --model "${m}" --root "${ROOT}" --stage smoke || rc=1
    python -m wf.research.mit.run --platform sb --model "${m}" --root "${ROOT}" --stage smoke || rc=1
    python -m wf.research.mit.smoke --root "${ROOT}" --cost > /dev/null || rc=1   # readout after every model
    cleanup; continue
  fi
  if ! NS=$(plan_n "${m}"); then echo "${m} is not in plan ${PLAN}"; rc=1; cleanup; continue; fi
  read -r N_LS N_SB <<< "${NS}"
  python -m wf.research.mit.gate --root "${ROOT}" --model "${m}" \
    --import-ls /storage/ice1/2/1/gmat3/research/LS --import-pa /storage/ice1/2/1/gmat3/research/PA || true
  if [[ ! -f "${ROOT}/ls/gates/${m}.json" ]]; then
    { python -m wf.research.ls.score --model "${m}" --partition practice --root "${ROOT}/ls" \
        && python -m wf.research.ls.gate --model "${m}" --root "${ROOT}/ls"; } || rc=1
  fi
  if [[ ! -f "${ROOT}/sb/gates/practice_${m}.json" ]]; then
    python -m wf.research.sb.score --model "${m}" --root "${ROOT}/sb" --stage practice || rc=1
  fi
  python -m wf.research.mit.run --platform ls --model "${m}" --root "${ROOT}" --stage eval --n "${N_LS}" || rc=1
  python -m wf.research.mit.run --platform sb --model "${m}" --root "${ROOT}" --stage eval --n "${N_SB}" || rc=1
  cleanup
done

rm -f "${MARK}"   # this job's own work is over; the analysis below must not wait for it
if [[ "${STAGE}" == "smoke" ]]; then
  python -m wf.research.mit.smoke --root "${ROOT}" --cost || rc=1
else
  FINAL=()
  [[ "${MIT_FINAL:-}" == "1" ]] && FINAL=(--force-final)
  python -m wf.research.mit.analysis --root "${ROOT}" --plan "${PLAN}" ${FINAL[@]+"${FINAL[@]}"} \
    --ls-frozen /storage/ice1/2/1/gmat3/research/LS --pa-frozen /storage/ice1/2/1/gmat3/research/PA || rc=1
fi
echo "=== MIT ${STAGE} END $(date) rc=${rc} ==="
exit ${rc}
