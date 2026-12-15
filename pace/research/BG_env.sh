# BG shared preamble (modelled on FU_env.sh, origin/research/followups-2026-12). The code directory is this file's own
# checkout, an immutable per-tag execution directory /storage/ice1/2/1/gmat3/research/BG/exec/<tag>/ that is never
# re-checked-out. Everything written goes to BG/runs_<hash of every prompt>, BG/logs and BG/.cache, outside the checkout.
set -euo pipefail
export BG_BASE=/storage/ice1/2/1/gmat3/research/BG
BG_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export BG_CODE
cd "${BG_CODE}"
BG_TAG="$(basename "${BG_CODE}")"
export BG_TAG
[[ "${BG_TAG}" =~ ^research-BG-(smoke|design-frozen|deviation)- ]] || { echo "${BG_CODE} is not named after a research-BG-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${BG_TAG}" || { echo "HEAD does not carry the tag ${BG_TAG}: refused"; exit 2; }
[[ "${BG_CODE}" == "${BG_BASE}/exec/${BG_TAG}" ]] || { echo "code must run from ${BG_BASE}/exec/${BG_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export BG_HF=/storage/ice1/2/1/gmat3/hfcache
export PYTHONPATH="${BG_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${BG_HF}" HF_HUB_CACHE="${BG_HF}" TRANSFORMERS_CACHE="${BG_HF}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${BG_BASE}/.cache"
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python       # LS's stack: torch 2.14.1+cu126, transformers 5.23.0
# one runs folder per set of prompts: a tag whose prompts changed can neither collide with nor reuse earlier scores
BG_ROOT="${BG_BASE}/runs_$("${PY}" -c 'from wf.research.bg.frozen import prompts_id; print(prompts_id())')"
[[ "${BG_ROOT}" =~ /runs_[0-9a-f]{12}$ ]] || { echo "no prompt hash: refused"; exit 2; }
export BG_ROOT
mkdir -p "${BG_ROOT}/weights" "${BG_BASE}/logs" "${XDG_CACHE_HOME}"
bg_group() { "${PY}" -c 'import sys; from wf.research.bg.frozen import GROUPS; print(" ".join(GROUPS[sys.argv[1]]))' "$1"; }
