# MX shared preamble (pattern of FU_env.sh). Code: an immutable per-tag checkout MX/exec/<tag>; outputs: MX/runs.
set -euo pipefail
export MX_BASE=/storage/ice1/2/1/gmat3/research/MX
MX_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MX_CODE MX_RUNS="${MX_BASE}/runs"
MX_TAG="$(basename "${MX_CODE}")"; export MX_TAG
[[ "${MX_TAG}" =~ ^research-MX-(practice|frozen|deviation)- ]] || { echo "${MX_CODE} is not named after a research-MX-* tag: refused"; exit 2; }
[[ "${MX_CODE}" == "${MX_BASE}/exec/${MX_TAG}" ]] || { echo "code must run from ${MX_BASE}/exec/${MX_TAG}: refused"; exit 2; }
cd "${MX_CODE}"
git tag --points-at HEAD | grep -qxF "${MX_TAG}" || { echo "HEAD does not carry ${MX_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} is set: refused"; exit 2; }; done
export PYTHONPATH="${MX_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export SHARED_HF=/storage/ice1/2/1/gmat3/hfcache
export HF_HOME="${SHARED_HF}" HF_HUB_CACHE="${SHARED_HF}" TRANSFORMERS_CACHE="${SHARED_HF}"
export XDG_CACHE_HOME="${MX_BASE}/.cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python      # torch 2.14.1+cu126, transformers 5.23.0 (PA-SB, LS)
mkdir -p "${MX_RUNS}/gates" "${MX_BASE}/logs" "${XDG_CACHE_HOME}"
