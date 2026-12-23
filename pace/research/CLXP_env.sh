# CLX proposer-only pilot: shared preamble. Runs only from an immutable per-tag checkout
# /storage/ice1/2/1/gmat3/research/CLXP/exec/<tag>/ whose HEAD carries the tag research-CLX-pilot-*.
set -euo pipefail
export CLXP_BASE=/storage/ice1/2/1/gmat3/research/CLXP
CLXP_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CLXP_CODE
cd "${CLXP_CODE}"
CLXP_TAG="$(basename "${CLXP_CODE}")"
export CLXP_TAG
[[ "${CLXP_TAG}" =~ ^research-CLX-pilot- ]] || { echo "${CLXP_CODE} is not named after a research-CLX-pilot-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${CLXP_TAG}" || { echo "HEAD does not carry tag ${CLXP_TAG}: refused"; exit 2; }
[[ "${CLXP_CODE}" == "${CLXP_BASE}/exec/${CLXP_TAG}" ]] || { echo "code must run from ${CLXP_BASE}/exec/${CLXP_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
[[ "$(sha256sum wf/textcraft/data/recipes_frozen.json | cut -c1-8)" == "5216d3a5" ]] || { echo "recipes_frozen.json missing or wrong: refused"; exit 2; }
export PYTHONPATH="${CLXP_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${CLXP_BASE}/.cache"
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
mkdir -p "${CLXP_BASE}/weights" "${CLXP_BASE}/logs" "${CLXP_BASE}/runs" "${XDG_CACHE_HOME}"
