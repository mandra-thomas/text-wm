# W2s2 shared preamble (every pace/W2s2_*.sbatch). W2_OUT and W2S2_OUT both point at the W2s2 tree; W2's and W2s's
# trees are read only. W2S2_PLAN (minimal|full) is fixed at submission and recorded by every run.
set -euo pipefail
export W2S2_ROOT="${W2S2_ROOT:-/storage/ice1/2/1/gmat3/research/W2s2}"
export W2S2_CODE="${W2S2_CODE:-${W2S2_ROOT}/code}"
cd "${W2S2_CODE}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export W2_OUT="${W2S2_ROOT}" W2S2_OUT="${W2S2_ROOT}" A_BACKBONE=olmo2-7b PYTHONPATH="${W2S2_CODE}" PYTHONDONTWRITEBYTECODE=1
export W2S2_PLAN="${W2S2_PLAN:?W2S2_PLAN (minimal or full) must be set at submission}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
"${PY}" -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== ${SLURM_JOB_NAME:-} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l) plan=${W2S2_PLAN} ==="
if [[ -n "${W2S2_DEV:-}" && "${W2S2_ROOT}" != /storage/ice1/2/1/gmat3/research/W2s2/dev/* ]]; then
  echo "W2S2_DEV is set but W2S2_ROOT=${W2S2_ROOT} is not a development tree; refusing"; exit 1   # implementation review S2
fi
if [[ -z "${W2S2_DEV:-}" ]]; then
  [[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
  git describe --exact-match --tags HEAD 2>/dev/null | grep -qE '^research-W2s2-(design-frozen|deviation)-' || { echo "not at a W2s2 tag; refusing"; exit 1; }
fi
gate_pass() { "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1" 2>/dev/null; }
