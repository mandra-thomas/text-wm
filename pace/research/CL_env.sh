# CL shared preamble for the job scripts (pace/research/CL_gpu.sbatch, CL_cpu.sbatch). Sourced with the code directory
# as the working directory. The code directory is an immutable per-tag execution directory
# /storage/ice1/2/1/gmat3/research/CL/exec/<tag>/ (a clone checked out at the tag, made read-only by
# pace/research/CL_make_exec.sh); every job refuses anything else.
set -euo pipefail
export CL_ROOT_MAIN=/storage/ice1/2/1/gmat3/research/CL
CODE="$(pwd)"
TAG="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
[[ "${TAG}" =~ ^research-CL- ]] || { echo "not at a research-CL-* tag: refused"; exit 2; }
[[ "${CODE}" == "${CL_ROOT_MAIN}/exec/${TAG}" ]] || { echo "code dir ${CODE} is not the exec dir of ${TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty exec dir: refused"; exit 2; }
export CL_TAG="${TAG}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${CL_ROOT_MAIN}/.cache"
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
echo "=== ${SLURM_JOB_NAME:-CL} START $(date) host=$(hostname) tag=${TAG} commit=$(git rev-parse HEAD) job=${SLURM_JOB_ID:-none} ==="
