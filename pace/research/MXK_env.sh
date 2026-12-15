# MXK shared preamble (MX_env.sh with MXK paths and tags). Code: an immutable per-tag checkout MXK/exec/<tag>; outputs: MXK/runs.
set -euo pipefail
export MXK_BASE=/storage/ice1/2/1/gmat3/research/MXK
MXK_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MXK_CODE MXK_RUNS="${MXK_BASE}/runs"
MXK_TAG="$(basename "${MXK_CODE}")"; export MXK_TAG
[[ "${MXK_TAG}" =~ ^research-MXK-(frozen|deviation)- ]] || { echo "${MXK_CODE} is not named after a research-MXK-* tag: refused"; exit 2; }
[[ "${MXK_CODE}" == "${MXK_BASE}/exec/${MXK_TAG}" ]] || { echo "code must run from ${MXK_BASE}/exec/${MXK_TAG}: refused"; exit 2; }
cd "${MXK_CODE}"
git tag --points-at HEAD | grep -qxF "${MXK_TAG}" || { echo "HEAD does not carry ${MXK_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} is set: refused"; exit 2; }; done
export PYTHONPATH="${MXK_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export SHARED_HF=/storage/ice1/2/1/gmat3/hfcache
export HF_HOME="${SHARED_HF}" HF_HUB_CACHE="${SHARED_HF}" TRANSFORMERS_CACHE="${SHARED_HF}"
export XDG_CACHE_HOME="${MXK_BASE}/.cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python      # torch 2.14.1+cu126, transformers 5.23.0 (PA-SB, LS)
mkdir -p "${MXK_RUNS}/scores" "${MXK_BASE}/logs" "${XDG_CACHE_HOME}"
