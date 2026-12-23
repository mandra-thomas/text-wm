#!/bin/bash
#SBATCH --job-name=CLXP
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6 --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/CLXP/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/CLXP/logs/%x_%j.err
# CLX proposer-only pilot (CLX_PILOT_SPEC.md). Submit with
#   CLXP_CODE_HINT=<exec dir> CLXP_MODEL=<tag> sbatch --export=ALL -p ice-gpu --constraint='(gpu-h100|gpu-h200)' \
#     -A coc -q coc-ice -t 16:00:00 --exclude=... pace/research/CLXP_run.sbatch
# Weights: downloaded per job to node-local disk (never shared storage), verified against the pinned manifest,
# then loaded with HF_HUB_OFFLINE=1. A job whose model has every episode recorded exits before downloading.
source "${CLXP_CODE_HINT:?}/pace/research/CLXP_env.sh"
START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + 57600 ))}"
STOP=$(( END - ${CLXP_MARGIN:-600} ))
MODEL="${CLXP_MODEL:?}"
OUT="${CLXP_BASE}/runs/${MODEL}"
echo "=== CLXP START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=${CLXP_TAG} model=${MODEL} ==="
if "${PY}" -m wf.research.clx.pilot done --model "${MODEL}" --out "${OUT}"; then echo "nothing to do"; exit 0; fi
IFS=, read -r CARD MIB DRIVER < <(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | head -1)
export CLXP_DRIVER="${DRIVER// /}"
echo "card: ${CARD}, ${MIB} MiB, driver ${CLXP_DRIVER}"
[[ "${CARD}" =~ (H100|H200) && "${MIB// /}" -ge 76000 ]] || { echo "wrong card: refused"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
LOCAL="${TMPDIR:-/tmp}/clxp_hf_${SLURM_JOB_ID:-x}_${MODEL}"
[[ "${LOCAL}" != /storage/* ]] || { echo "TMPDIR is on shared storage: refused"; exit 6; }
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; }
trap cleanup EXIT
mkdir -p "${LOCAL}"; df -h "${LOCAL}" | tail -1
echo "=== weights: downloading ${MODEL} to ${LOCAL} $(date) ==="
HF_HUB_OFFLINE=0 HF_HUB_CACHE="${LOCAL}" HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.clx.pilot fetch \
  --model "${MODEL}" --cache "${LOCAL}" --out "${CLXP_BASE}/weights/${MODEL}_${SLURM_JOB_ID:-x}.json"
export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}" HF_HUB_OFFLINE=1
echo "=== weights ready $(date) ==="
set +e
"${PY}" -m wf.research.clx.pilot run --model "${MODEL}" --out "${OUT}" --stop-epoch "${STOP}"
rc=$?
set -e
echo "=== CLXP END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s ==="
exit "${rc}"
