# DS-R shared preamble for ICE Slurm jobs (modelled on BG_env.sh).
# Runs strictly from an immutable per-tag checkout /storage/ice1/2/1/gmat3/research/DSR/exec/<tag>/.
set -euo pipefail
export DSR_BASE=/storage/ice1/2/1/gmat3/research/DSR
DSR_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DSR_CODE
cd "${DSR_CODE}"
DSR_TAG="$(basename "${DSR_CODE}")"
export DSR_TAG
[[ "${DSR_TAG}" =~ ^research-DSR-(smoke|design-frozen|deviation)- ]] || { echo "${DSR_CODE} is not named after a research-DSR-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${DSR_TAG}" || { echo "HEAD does not carry tag ${DSR_TAG}: refused"; exit 2; }
[[ "${DSR_CODE}" == "${DSR_BASE}/exec/${DSR_TAG}" ]] || { echo "code must run from ${DSR_BASE}/exec/${DSR_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export DSR_HF=/storage/ice1/2/1/gmat3/hfcache
export PYTHONPATH="${DSR_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${DSR_HF}" HF_HUB_CACHE="${DSR_HF}" TRANSFORMERS_CACHE="${DSR_HF}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${DSR_BASE}/.cache"
export PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export DSR_ITEMS="${DSR_CODE}/data/ds/dsr_items_v1.jsonl.gz"
(cd "${DSR_CODE}/data/ds" && sha256sum -c --quiet dsr_items_v1.jsonl.gz.sha256) || { echo "items checksum mismatch: refused"; exit 2; }
DSR_ITEMS_HASH="$(cut -c1-12 "${DSR_CODE}/data/ds/dsr_items_v1.jsonl.gz.sha256")"
export DSR_ROOT="${DSR_BASE}/runs_${DSR_ITEMS_HASH}"
mkdir -p "${DSR_ROOT}/weights" "${DSR_BASE}/logs" "${XDG_CACHE_HOME}"
