# QF preamble (notes/research/QF_design.md), sourced by QF_job.sbatch and QF_submit.sh. Follows FU_env.sh: code runs from
# an immutable per-tag checkout QF/exec/<tag>/ that is never re-checked-out; outputs go to QF/runs/.
set -euo pipefail
export QF_BASE=/storage/ice1/2/1/gmat3/research/QF
QF_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export QF_CODE QF_RUNS="${QF_BASE}/runs" QF_PA=/storage/ice1/2/1/gmat3/research/PA QF_NATCONS=/storage/ice1/2/1/gmat3/research/natcons
cd "${QF_CODE}"
QF_TAG="$(basename "${QF_CODE}")"
export QF_TAG
[[ "${QF_TAG}" =~ ^research-QF-([a-z0-9-]*)(frozen|deviation)- ]] || { echo "${QF_CODE} is not named after a research-QF-*frozen-* or -deviation-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${QF_TAG}" || { echo "HEAD does not carry the tag ${QF_TAG}: refused"; exit 2; }
[[ "${QF_CODE}" == "${QF_BASE}/exec/${QF_TAG}" ]] || { echo "code must run from ${QF_BASE}/exec/${QF_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} is set: refused"; exit 2; }; done
export PYTHONPATH="${QF_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${QF_BASE}/.cache"
export PY_SERVE=/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python   # transformers 4.51.3 (natcons anchors)
export PY_SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python          # transformers 5.23.0 (PA-SB)
export TWPY=/storage/ice1/2/1/gmat3/research/F2/twenv/bin/python         # TextWorld 1.8.0 (PA-SB's build)
mkdir -p "${QF_RUNS}" "${QF_BASE}/logs" "${XDG_CACHE_HOME}"
