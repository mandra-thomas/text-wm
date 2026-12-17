#!/bin/bash
#SBATCH --job-name=PAS-DSR
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSR/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSR/logs/%x_%j.err
# One model (and optional shard) on one GPU. Env vars set at submit:
#   DSR_CODE_HINT  path to /storage/ice1/2/1/gmat3/research/DSR/exec/<tag>
#   DSR_MODEL      model tag in wf.research.ds.models.ROSTER
#   DSR_PART       smoke | dev | confirmatory | all
#   DSR_SHARD      e.g. 0/1 (default 0/1)
#   DSR_LIMIT_S    wall limit in seconds (used for clean exit-3 stop margin)
#   DSR_MIN_MIB    minimum GPU VRAM in MiB (default 40000; 76000 for 27-31B)
source "${DSR_CODE_HINT:?}/pace/research/DSR_env.sh"
START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${DSR_LIMIT_S:-7200} ))}"
STOP=$(( END - ${DSR_MARGIN:-300} ))
MODEL="${DSR_MODEL:?}"
PART="${DSR_PART:-all}"
SHARD="${DSR_SHARD:-0/1}"
MIN_MIB="${DSR_MIN_MIB:-40000}"

echo "=== DSR START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=${DSR_TAG} model=${MODEL} part=${PART} shard=${SHARD}"
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
echo "card: ${CARD}, ${MIB} MiB (need ${MIN_MIB})"
[[ "${CARD}" =~ (L40S|A100|H100|H200) && "${MIB// /}" -ge "${MIN_MIB}" ]] || { echo "wrong card: refused"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT

WEIGHTS_MODE="$("${PY}" -c 'import sys; from wf.research.ds.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${MODEL}")"
if [[ "${WEIGHTS_MODE}" == "local" ]]; then
  LOCAL="${TMPDIR:-/tmp}/dsr_hf_${SLURM_JOB_ID:-x}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: downloading ${MODEL} to ${LOCAL} $(date)"
  HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.natcons.weights \
    --model "${MODEL}" --cache "${LOCAL}" --out "${DSR_ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-x}.json"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}" HF_HUB_OFFLINE=1
fi

OUT="${DSR_ROOT}/${PART}/${MODEL}"
mkdir -p "${OUT}"
set +e
"${PY}" -m wf.research.ds.score \
  --model "${MODEL}" \
  --items "${DSR_ITEMS}" \
  --out "${OUT}" \
  --partition "${PART}" \
  --shard "${SHARD}" \
  --stop-epoch "${STOP}"
rc=$?
set -e

if (( rc == 0 )); then
  sh_idx=$(printf "%02d" "${SHARD%%/*}")
  tmp="${OUT}/.COMPLETE_${sh_idx}.tmp.$$"; date "+%FT%T%z" > "${tmp}"; mv -f "${tmp}" "${OUT}/COMPLETE_shard${sh_idx}"
fi
cleanup
echo "=== DSR END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
