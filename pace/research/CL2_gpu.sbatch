#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/CL2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/CL2/logs/%x_%j.err
# CL2 GPU stages, submitted only by CL2_submit.sh. Variables: CL2_CODE, CL2_RUN, CL2_STAGE (smoke | main | all),
# CL2_MODELS (a:b), CL2_TIER (main, all), CL2_LIMIT_S (the job's limit in seconds), CL2_MIN_MIB (smallest card allowed).
# smoke: the contrast-blind smoke of each model, then the readout.
# main:  per model, gate states (neutral line), the gate (written before any goal prompt), and only if it says evaluate
#        the goal line on the map-fitting states and the evaluation. Every stage resumes; a clean stop exits 3.
# all:   smoke, then main, in one job (for the model that needs an 80 GB card). It goes on only if the smoke's fixed
#        checks pass (tokenization, repeat check); both are in the smoke folder before the gate starts.
set -euo pipefail
cd "${CL2_CODE:?}"
# shellcheck disable=SC1091
source pace/research/CL2_env.sh
START=$(date +%s); RUN="${CL2_RUN:?}"; LIMIT_S="${CL2_LIMIT_S:?}"
read -r -a MODELS <<< "${CL2_MODELS//:/ }"
mkdir -p "${RUN}/weights"
CARD=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
echo "card: ${CARD}"
[[ "${CARD}" =~ (L40S|A100|H100|H200) ]] || { echo "unexpected card: stopped before loading any weights"; exit 4; }
(( ${CARD##*, } >= ${CL2_MIN_MIB:?} )) || { echo "card too small (need ${CL2_MIN_MIB} MiB): stopped before loading any weights"; exit 4; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
left() { echo $(( START + LIMIT_S - 240 - $(date +%s) )); }
weights() {  # node-local, manifest-checked download for the models without shared weights (CL's route, from LS)
  cleanup
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
  if [[ "$("${PY}" -c 'import sys; from wf.research.cl.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")" == local ]]; then
    LOCAL="${TMPDIR:-/tmp}/cl2_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" || return 1
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.cl.weights --model "$1" \
      --cache "${LOCAL}" --out "${RUN}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
    export HF_HUB_CACHE="${LOCAL}"
  fi
}
score() { "${PY}" -m wf.research.cl2.run --model "$1" --partition "$2" --root "${RUN}" --limit-s "$(left)" "${@:3}"; }
rc=0
for m in "${MODELS[@]}"; do
  if (( $(left) < 240 )); then echo "=== too little time left: ${m} not started ==="; rc=3; break; fi
  if [[ "${CL2_STAGE}" != smoke && -f "${RUN}/eval/${m}/DONE.json" ]]; then echo "=== ${m} already evaluated ==="; continue; fi
  if [[ "${CL2_STAGE}" != smoke && -f "${RUN}/gates/${m}.json" ]] && ! grep -q '"evaluate": true' "${RUN}/gates/${m}.json"; then
    echo "=== ${m} already stopped by its gate ==="; continue; fi
  weights "${m}" || { echo "=== weights failed for ${m} ==="; rc=1; continue; }
  case "${CL2_STAGE}" in
    smoke) parts=(smoke) ;; main) parts=(gate GATE gate_goal eval) ;; all) parts=(smoke gate GATE gate_goal eval) ;;
    *) echo "unknown stage"; exit 2 ;;
  esac
  for p in "${parts[@]}"; do
    r=0
    if [[ "${p}" == GATE ]]; then
      "${PY}" -m wf.research.cl2.gate --model "${m}" --root "${RUN}" --tier "${CL2_TIER:?}" || { echo "=== gate crashed for ${m} ==="; rc=1; break; }
      grep -q '"evaluate": true' "${RUN}/gates/${m}.json" || { echo "=== ${m}: the gate stops it ==="; break; }
      continue
    fi
    if [[ "${p}" == eval ]]; then score "${m}" eval --tier "${CL2_TIER}" || r=$?; else score "${m}" "${p}" || r=$?; fi
    if (( r == 3 )); then rc=3; break 2; fi
    if (( r != 0 )); then echo "=== ${p} failed for ${m} (rc ${r}) ==="; rc=1; break; fi
  done
done
[[ "${CL2_STAGE}" == main ]] || { "${PY}" -m wf.research.cl2.smoke --root "${RUN}" || rc=1; }
echo "=== CL2 ${CL2_STAGE} END $(date) rc=${rc} ==="
exit "${rc}"
