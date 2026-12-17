#!/bin/bash
#SBATCH --job-name=PAS-DSCL
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# Closed-loop paired DepDAG runner (DS-CL, Priority 1 + Priority 2 selective correction).
#
# Required env vars:
#   DSPA_CODE_HINT  /storage/ice1/2/1/gmat3/research/DSPA/exec/<tag>
#   DSCL_MODEL      tag in wf.research.ds.models.ROSTER
#   DSCL_SHARD      i/n (0-indexed)
# Optional:
#   DSCL_N_PER_CELL default 30 (x 6 cells = 180 paired episodes)
#   DSCL_SEED       default 20261218
#   DSCL_CALIB      default data/ds_pa/dscl_calib_v1.json
#   DSCL_OUT        default /storage/ice1/2/1/gmat3/research/DSPA/runs/dscl_depdag/<model>
#   DSCL_LIMIT_S    default 2700
#   DSCL_MIN_MIB    default 40000 (76000 for 27-31B)
source "${DSPA_CODE_HINT:?}/pace/research/DSPA_env.sh"
START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${DSCL_LIMIT_S:-2700} ))}"
STOP=$(( END - ${DSCL_MARGIN:-240} ))
MODEL="${DSCL_MODEL:?}"
MIN_MIB="${DSCL_MIN_MIB:-40000}"

echo "=== DSCL START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=${DSPA_TAG} model=${MODEL} shard=${DSCL_SHARD:-0/1} ==="
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
echo "card: ${CARD}, ${MIB} MiB (need ${MIN_MIB})"
[[ "${CARD}" =~ (L40S|A100|H100|H200|A40) && "${MIB// /}" -ge "${MIN_MIB}" ]] || { echo "wrong card: refused"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT

WEIGHTS_MODE="$("${PY}" -c 'import sys; from wf.research.ds.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${MODEL}")"
if [[ "${WEIGHTS_MODE}" == "local" ]]; then
  LOCAL="${TMPDIR:-/tmp}/dscl_hf_${SLURM_JOB_ID:-x}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: downloading ${MODEL} to ${LOCAL} $(date) ==="
  HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.natcons.weights \
    --model "${MODEL}" --cache "${LOCAL}" --out "${DSPA_BASE}/weights/${MODEL}_${SLURM_JOB_ID:-x}.json"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}" HF_HUB_OFFLINE=1
fi

OUT="${DSCL_OUT:-${DSPA_BASE}/runs/dscl_depdag/${MODEL}}"
mkdir -p "${OUT}"
EXTRA=()
if [[ -n "${DSCL_CONDS:-}" ]]; then
  EXTRA+=(--conds "${DSCL_CONDS//+/,}")
fi
if [[ -n "${DSCL_PROPOSER:-}" ]]; then
  EXTRA+=(--proposer "${DSCL_PROPOSER}")
fi
if [[ -n "${DSCL_PROPOSER_MODEL:-}" ]]; then
  EXTRA+=(--proposer-model "${DSCL_PROPOSER_MODEL}")
fi
if [[ -n "${DSCL_PROPOSER_K:-}" ]]; then
  EXTRA+=(--proposer-k "${DSCL_PROPOSER_K}")
fi
if [[ -n "${DSCL_PROPOSER_TEMP:-}" ]]; then
  EXTRA+=(--proposer-temp "${DSCL_PROPOSER_TEMP}")
fi
if [[ -n "${DSCL_SHAM_RATE:-}" ]]; then
  EXTRA+=(--sham-rate "${DSCL_SHAM_RATE}")
fi

set +e
PYTHONPATH="${DSPA_CODE}" "${PY}" -m wf.research.ds_pa.closed_loop_depdag \
  --model "${MODEL}" \
  --calib "${DSCL_CALIB:-data/ds_pa/dscl_calib_v1.json}" \
  --n-per-cell "${DSCL_N_PER_CELL:-30}" \
  --seed "${DSCL_SEED:-20261218}" \
  --shard "${DSCL_SHARD:-0/1}" \
  --stop-epoch "${STOP}" \
  --log-trace \
  --out "${OUT}" \
  "${EXTRA[@]}"
rc=$?
set -e
echo "=== DSCL END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s ==="
exit "${rc}"
