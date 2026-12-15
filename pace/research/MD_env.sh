# MD shared preamble (copied from BG_env.sh, names changed). The code directory is this file's own
# checkout, an immutable per-tag execution directory /storage/ice1/2/1/gmat3/research/MD/exec/<tag>/ that is never
# re-checked-out. Everything written goes to MD/runs_<hash of every prompt>, MD/logs and MD/.cache, outside the checkout.
set -euo pipefail
export MD_BASE=/storage/ice1/2/1/gmat3/research/MD
MD_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MD_CODE
cd "${MD_CODE}"
MD_TAG="$(basename "${MD_CODE}")"
export MD_TAG
[[ "${MD_TAG}" =~ ^research-MD-(smoke|design-frozen|deviation)- ]] || { echo "${MD_CODE} is not named after a research-MD-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${MD_TAG}" || { echo "HEAD does not carry the tag ${MD_TAG}: refused"; exit 2; }
[[ "${MD_CODE}" == "${MD_BASE}/exec/${MD_TAG}" ]] || { echo "code must run from ${MD_BASE}/exec/${MD_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export MD_HF=/storage/ice1/2/1/gmat3/hfcache
export PYTHONPATH="${MD_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${MD_HF}" HF_HUB_CACHE="${MD_HF}" TRANSFORMERS_CACHE="${MD_HF}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${MD_BASE}/.cache"
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python       # LS's stack: torch 2.14.1+cu126, transformers 5.23.0
# one runs folder per set of prompts: a tag whose prompts changed can neither collide with nor reuse earlier scores
MD_ROOT="${MD_BASE}/runs_$("${PY}" -c 'from wf.research.md.frozen import prompts_id; print(prompts_id())')"
[[ "${MD_ROOT}" =~ /runs_[0-9a-f]{12}$ ]] || { echo "no prompt hash: refused"; exit 2; }
export MD_ROOT
mkdir -p "${MD_ROOT}/weights" "${MD_BASE}/logs" "${XDG_CACHE_HOME}"
md_group() { "${PY}" -c 'import sys; from wf.research.md.frozen import GROUPS; print(" ".join(GROUPS[sys.argv[1]]))' "$1"; }
