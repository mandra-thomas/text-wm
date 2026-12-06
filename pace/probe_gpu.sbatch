#!/bin/bash
#SBATCH --job-name=X-probe
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X_probe_%j.out
#SBATCH --error=logs/X_probe_%j.err
#
# Gate-only probes (training_origin_design.md, entries P2-P4): PROBES=key1:key2:... (wf.research.probe.PROBES).
# A checkpoint whose pinned snapshot is in the shared cache is read from it offline; any other is downloaded to
# node-local disk (never scratch), scored, and deleted before the next one; an exit trap removes it on failure.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
C_ROOT=/storage/ice1/2/1/gmat3/research/C
OUT=/storage/ice1/2/1/gmat3/research/X/probe
SHARED=/storage/ice1/2/1/gmat3/hfcache
LOCAL="/tmp/wf_Xprobe_${SLURM_JOB_ID:-local}"
mkdir -p "${LOCAL}" "${OUT}" logs
trap 'rm -rf "${LOCAL}"' EXIT
SHA=$(cut -d' ' -f1 "${C_ROOT}/inputs/items_C.sha256")
echo "=== probes [${PROBES:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
rc=0
for k in ${PROBES//:/ }; do
  read -r repo rev < <(python -c "from wf.research.probe import PROBES as P; print(P['${k}']['repo'], P['${k}']['revision'])")
  if [[ -d "${SHARED}/models--${repo//\//--}/snapshots/${rev}" ]]; then
    export HF_HUB_CACHE="${SHARED}" TRANSFORMERS_CACHE="${SHARED}" HF_HUB_OFFLINE=1
  else
    free=$(df --output=avail -BG /tmp | tail -1 | tr -dc 0-9)
    if (( free < 40 )); then echo "node-local /tmp has ${free} GB free (< 40): skipping ${k}"; rc=1; continue; fi
    export HF_HUB_CACHE="${LOCAL}/hub" TRANSFORMERS_CACHE="${LOCAL}/hub"; unset HF_HUB_OFFLINE
  fi
  echo "--- ${k} ${repo}@${rev} cache=${HF_HUB_CACHE} $(date)"
  python -m wf.research.probe --ckpt "${k}" --items "${C_ROOT}/inputs/items_C.jsonl" --items-sha "${SHA}" \
    --out-root "${OUT}" || rc=1
  rm -rf "${LOCAL}/hub"
done
echo "=== probes END $(date) rc=${rc} ==="
exit ${rc}
