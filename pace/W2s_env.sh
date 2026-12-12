# W2s shared preamble (every pace/W2s_*.sbatch). W2_OUT and W2S_OUT both point at the W2s tree: W2's tree is read only.
set -euo pipefail
export W2S_ROOT="/storage/ice1/2/1/gmat3/research/W2s"
export W2S_CODE="${W2S_CODE:-${W2S_ROOT}/code}"  # W2s-D1: the analysis runs from its own checkout
cd "${W2S_CODE}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export W2_OUT="${W2S_ROOT}" W2S_OUT="${W2S_ROOT}" A_BACKBONE=olmo2-7b PYTHONPATH="${W2S_CODE}" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
"${PY}" -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== ${SLURM_JOB_NAME:-} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l) ==="
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
git describe --exact-match --tags HEAD 2>/dev/null | grep -qE '^research-W2s-(design-frozen|deviation)-' || { echo "not at a W2s tag; refusing"; exit 1; }
