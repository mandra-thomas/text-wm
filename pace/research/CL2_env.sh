# CL2 job preamble, sourced with the exec dir as working directory (adapted from CL_env.sh).
set -euo pipefail
export CL2_ROOT=/storage/ice1/2/1/gmat3/research/CL2
CODE="$(pwd -P)"
TAG="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
[[ "${TAG}" =~ ^research-CL2-(smoke|design-frozen|deviation)- ]] || { echo "not at a research-CL2-* tag: refused"; exit 2; }
[[ "${CODE}" == "${CL2_ROOT}/exec/${TAG}" ]] || { echo "code dir ${CODE} is not the exec dir of ${TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty exec dir: refused"; exit 2; }
export CL2_TAG="${TAG}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="${CODE}/.cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV TRANSFORMERS_CACHE
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
echo "=== ${SLURM_JOB_NAME:-CL2} START $(date) host=$(hostname) tag=${TAG} commit=$(git rev-parse HEAD) job=${SLURM_JOB_ID:-none} ==="
