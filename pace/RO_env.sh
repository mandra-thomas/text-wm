# RO shared preamble (sourced by pace/RO_*.sbatch). The code is the immutable per-tag execution folder
# ${RO_EXEC_BASE}/<tag> that the submit helper derived from its own location; the job re-derives the folder from this
# file's location and refuses anything else: another folder, a checkout not exactly at that tag, a dirty tree, a tag
# outside the RO patterns. Outputs go to ${RO_RUNS}. Nothing here starts a server or downloads anything.
set -euo pipefail
RO_EXEC_BASE=/storage/ice1/2/1/gmat3/research/RO/exec
RO_RUNS=/storage/ice1/2/1/gmat3/research/RO/runs
RO_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RO_TAG="$(basename "${RO_CODE}")"
[[ "$(dirname "${RO_CODE}")" == "${RO_EXEC_BASE}" ]] || { echo "code folder ${RO_CODE} is not under ${RO_EXEC_BASE}: refused"; exit 2; }
[[ "${RO_TAG}" =~ ^research-RO-(smoke|design-frozen|deviation)- ]] || { echo "folder name ${RO_TAG} is not an RO tag: refused"; exit 2; }
[[ "$(git -C "${RO_CODE}" describe --exact-match --tags HEAD 2>/dev/null)" == "${RO_TAG}" ]] \
  || { echo "checkout in ${RO_CODE} is not exactly at tag ${RO_TAG}: refused"; exit 2; }
[[ -z "$(git -C "${RO_CODE}" status --porcelain)" ]] || { echo "dirty checkout (untracked files included): refused"; exit 2; }
[[ -z "${RO_EXPECT_TAG:-}" || "${RO_EXPECT_TAG}" == "${RO_TAG}" ]] \
  || { echo "submitted for ${RO_EXPECT_TAG}, running from ${RO_TAG}: refused"; exit 2; }
cd "${RO_CODE}"
export RO_CODE RO_TAG RO_RUNS
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${RO_CODE}"
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python   # torch 2.14.1+cu126, transformers 5.23.0 (every roster model)
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
echo "=== ${SLURM_JOB_NAME:-RO} START $(date) host=$(hostname) tag=${RO_TAG} commit=$(git rev-parse HEAD) job=${SLURM_JOB_ID:-none} ==="
mkdir -p "${RO_RUNS}/logs" "${RO_RUNS}/gates" "${RO_RUNS}/weights"
ro_weights_of() { "${PY}" -c 'import sys; from wf.research.ro.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1"; }
ro_check_shared() {  # every shared-cache snapshot must exist before any GPU time is used
  "${PY}" - "$@" <<'PYEOF' || { echo "a pinned snapshot is missing from the shared cache: refused"; exit 2; }
import os, sys
from wf.research.ro.models import ROSTER
bad = []
for m in sys.argv[1:]:
    s = ROSTER[m]
    if s.weights != "shared":
        continue
    d = os.path.join(os.environ["HF_HUB_CACHE"], "models--" + s.hf_id.replace("/", "--"), "snapshots", s.revision)
    if not (os.path.isdir(d) and os.listdir(d)):
        bad.append(m)
sys.exit(1 if bad else 0)
PYEOF
}
RO_LOCAL=""
ro_cleanup_local() { if [[ -n "${RO_LOCAL}" && -d "${RO_LOCAL}" ]]; then rm -rf "${RO_LOCAL:?}"; fi; RO_LOCAL=""; }
trap ro_cleanup_local EXIT
ro_fetch_local() {  # <model>: node-local download, free-space check, SHA-256 against the committed manifest
  ro_cleanup_local
  RO_LOCAL="${TMPDIR:-/tmp}/ro_hf_${SLURM_JOB_ID:-local}_$1"
  mkdir -p "${RO_LOCAL}" || return 1
  echo "=== weights: download $1 into ${RO_LOCAL} $(date) ==="
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="${RO_LOCAL}" HF_XET_CACHE="${RO_LOCAL}/xet" \
    "${PY}" -m wf.research.ro.weights --model "$1" --cache "${RO_LOCAL}" \
    --out "${RO_RUNS}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
  echo "=== weights verified $(date) ==="
}
ro_cache_for() {  # <model>: the HF cache to read (node-local after a verified download, else the shared cache)
  if [[ "$(ro_weights_of "$1")" == local ]]; then echo "${RO_LOCAL}"; else echo "${HF_HUB_CACHE}"; fi
}
