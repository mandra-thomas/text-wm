#!/bin/bash
#SBATCH --job-name=CL-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/CL/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/CL/logs/%x_%j.err
# CL GPU stages (notes/research/CL_design.md, section 9), submitted only by pace/research/CL_submit.sh, which sets
# -A, -q, -p, --constraint, --mem, -t, --nice, --deadline and these variables:
#   CL_RUN      output folder (/storage/ice1/2/1/gmat3/research/CL/runs/<run>)
#   CL_MODELS   roster tags separated by ':' (run in this order, one after the other on this GPU)
#   CL_STAGE    smoke | main
#   CL_PLAN     minimal | expanded (main only)
#   CL_LIMIT_S  the job's -t limit in seconds
# smoke: per model, the contrast-blind smoke partition (goal-neutral prompts only: tokenization, agreement, timing).
# main:  per model, the gate partition (goal-neutral only), the competence gate (gates/<model>.json, written before any
#        goal-conditioned prompt is scored), then, only if the gate says evaluate, the goal role on the gate-fit
#        episodes (gate_goal, for the secondary role-specific maps) and the evaluation partition (both roles).
# Every stage is resumable (per-episode appends, atomic DONE.json); a model that runs out of time exits 3 (partial) and
# the next model is not started; resubmitting the same stage resumes.
set -euo pipefail
cd "${CL_CODE:?}"     # the exec dir; CL_env.sh refuses anything else
# shellcheck disable=SC1091
source pace/research/CL_env.sh
START=$(date +%s)
RUN="${CL_RUN:?}"; STAGE="${CL_STAGE:?}"; LIMIT_S="${CL_LIMIT_S:?}"; MARGIN_S=300
read -r -a MODELS <<< "${CL_MODELS//:/ }"
mkdir -p "${RUN}" "${RUN}/weights"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model>: node-local download for the stronger roster (manifest-checked), else the shared offline cache
  cleanup
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
  local w
  w=$("${PY}" -c 'import sys; from wf.research.cl.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")
  if [[ "${w}" == local ]]; then
    LOCAL="${TMPDIR:-/tmp}/cl_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" || return 1
    echo "=== weights: download $1 into ${LOCAL} $(date) ==="
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.cl.weights --model "$1" \
      --cache "${LOCAL}" --out "${RUN}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
    echo "=== weights verified $(date) ==="
    export HF_HUB_CACHE="${LOCAL}"
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
left() { echo $(( START + LIMIT_S - MARGIN_S - $(date +%s) )); }
rc=0
for m in "${MODELS[@]}"; do
  if (( $(left) < 600 )); then echo "=== less than 10 min left: ${m} not started ==="; rc=3; break; fi
  weights "${m}" || { echo "=== weights failed for ${m} ==="; rc=1; continue; }
  case "${STAGE}" in
    smoke)
      "${PY}" -m wf.research.cl.run --model "${m}" --partition smoke --root "${RUN}" --limit-s "$(left)" || rc=$? ;;
    main)
      PLAN="${CL_PLAN:?}"
      set +e
      "${PY}" -m wf.research.cl.run --model "${m}" --partition gate --root "${RUN}" --limit-s "$(left)"; r=$?
      set -e
      if (( r == 3 )); then rc=3; break; fi
      if (( r != 0 )); then echo "=== gate scoring failed for ${m} (rc ${r}): not assessable ==="; rc=1; cleanup; continue; fi
      "${PY}" -m wf.research.cl.gate --model "${m}" --root "${RUN}" || { echo "=== gate crashed for ${m}: treated as failed ==="; rc=1; cleanup; continue; }
      EVAL=$("${PY}" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["evaluate"]))' "${RUN}/gates/${m}.json")
      if [[ "${EVAL}" != 1 ]]; then echo "=== ${m} not competent: evaluation not scored ==="; cleanup; continue; fi
      set +e
      "${PY}" -m wf.research.cl.run --model "${m}" --partition gate_goal --root "${RUN}" --limit-s "$(left)"; r=$?
      set -e
      if (( r == 3 )); then rc=3; break; fi
      (( r == 0 )) || { echo "=== gate_goal failed for ${m} (rc ${r}); the evaluation still runs ==="; rc=1; }
      set +e
      "${PY}" -m wf.research.cl.run --model "${m}" --partition eval --plan "${PLAN}" --root "${RUN}" --limit-s "$(left)"; r=$?
      set -e
      if (( r == 3 )); then rc=3; break; fi
      (( r == 0 )) || rc=1 ;;
    *) echo "unknown stage"; exit 2 ;;
  esac
  cleanup
done
echo "=== CL ${STAGE} END $(date) rc=${rc} ==="
exit "${rc}"
