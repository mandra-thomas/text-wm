# DS-PA / DS-Q shared preamble for ICE Slurm jobs (modelled on DSR_env.sh).
# Runs strictly from an immutable per-tag checkout /storage/ice1/2/1/gmat3/research/DSPA/exec/<tag>/.
set -euo pipefail
export DSPA_BASE=/storage/ice1/2/1/gmat3/research/DSPA
DSPA_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DSPA_CODE
cd "${DSPA_CODE}"
DSPA_TAG="$(basename "${DSPA_CODE}")"
export DSPA_TAG
[[ "${DSPA_TAG}" =~ ^research-DSPA-(smoke|design-frozen|deviation)- ]] || { echo "${DSPA_CODE} is not named after a research-DSPA-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${DSPA_TAG}" || { echo "HEAD does not carry tag ${DSPA_TAG}: refused"; exit 2; }
[[ "${DSPA_CODE}" == "${DSPA_BASE}/exec/${DSPA_TAG}" ]] || { echo "code must run from ${DSPA_BASE}/exec/${DSPA_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export DSPA_HF=/storage/ice1/2/1/gmat3/hfcache
export PYTHONPATH="${DSPA_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${DSPA_HF}" HF_HUB_CACHE="${DSPA_HF}" TRANSFORMERS_CACHE="${DSPA_HF}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${DSPA_BASE}/.cache"
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
mkdir -p "${DSPA_BASE}/weights" "${DSPA_BASE}/logs" "${DSPA_BASE}/runs" "${XDG_CACHE_HOME}"
