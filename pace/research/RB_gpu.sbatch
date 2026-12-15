#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --gres=gpu:1
# RB GPU job (notes/research/RB_design.md, section 9), submitted only by pace/research/RB_submit.sh, which sets the
# resources and: RB_EXEC (per-tag execution folder), RB_TAG, RB_ROOT, RB_STAGE (calib | main | full), RB_MIN_GB (smallest card accepted), RB_MODELS (a:b, run one
# after another), RB_LIMIT_S (the requested limit). Structure from RO_gpu.sbatch (origin/research/rollout): the clean-stop
# time is the earliest of Slurm's granted end, the limit and the deadline, less a margin. Every stage resumes.
set -euo pipefail
START=$(date +%s)
cd "${RB_EXEC:?}"
[[ "$(git describe --exact-match --tags HEAD)" == "${RB_TAG:?}" && -z "$(git status --porcelain)" ]] \
  || { echo "not a clean checkout of ${RB_TAG}: refused"; exit 2; }
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
SHARED=/storage/ice1/2/1/gmat3/hfcache
export PATH="$(dirname "${PY}"):${PATH}" PYTHONPATH="${RB_EXEC}" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${RB_ROOT}/.cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
unset WF_MOCK_SCORE
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
"${PY}" -m wf.research.rb.frozen --check
# the card, before any download: an NVIDIA card of at least RB_MIN_GB (nvidia-smi reports MiB)
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)
echo "card: ${CARD}, ${MIB// /} MiB"
[[ "${CARD}" == *NVIDIA* ]] && (( ${MIB// /} >= ${RB_MIN_GB:?} * 1000 )) || { echo "wrong card for ${RB_MODELS}: refused"; exit 5; }
END=$(( START + ${RB_LIMIT_S:?} ))
E="${SLURM_JOB_END_TIME:-0}"                       # epoch seconds, set by Slurm; used only if it is a later time than the start
[[ "${E}" =~ ^[0-9]+$ ]] && (( E > START )) || E=${END}
D=$(date -d "2026-12-16T21:00:00" +%s)
(( E < END )) && END=$E; (( D < END )) && END=$D
STOP=$(( END - 180 ))
LOCAL="${TMPDIR:-/tmp}/rb_hf_${SLURM_JOB_ID:-local}"
trap 'rm -rf "${LOCAL:?}"' EXIT
echo "=== RB ${RB_STAGE} ${RB_MODELS} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) stop=$(date -d @${STOP}) ==="
rc=0
for m in ${RB_MODELS//:/ }; do
  if (( $(date +%s) + 120 > STOP )); then echo "no time left for ${m}"; rc=3; break; fi
  CACHE="${SHARED}"
  if [[ "$("${PY}" -c 'import sys; from wf.research.rb.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${m}")" == local ]]; then
    CACHE="${LOCAL}/${m}"
    mkdir -p "${CACHE}" "${RB_ROOT}/weights"
    echo "=== ${m}: node-local download $(date) ==="
    HF_HUB_OFFLINE=0 HF_HUB_CACHE="${CACHE}" HF_XET_CACHE="${CACHE}/xet" "${PY}" -m wf.research.rb.fetch --model "${m}" \
      --cache "${CACHE}" --out "${RB_ROOT}/weights/${m}_${SLURM_JOB_ID:-local}.json" || { echo "${m}: download failed"; rc=4; continue; }
  fi
  echo "=== ${m}: ${RB_STAGE} $(date) ==="
  r=0
  HF_HUB_OFFLINE=1 HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.rb.run "${RB_STAGE}" --model "${m}" --root "${RB_ROOT}" \
    --stop-at "${STOP}" || r=$?
  (( r == 0 )) || rc=$r
  [[ "${CACHE}" == "${SHARED}" ]] || rm -rf "${CACHE:?}"
  echo "=== ${m}: exit ${r} $(date) ==="
done
echo "=== RB END $(date) rc=${rc} ==="
exit ${rc}
