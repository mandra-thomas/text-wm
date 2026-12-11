# W2 shared preamble (sourced by every pace/W2_*.sbatch). No secrets, no pace.env: every variable is set here.
set -euo pipefail
export W2_ROOT="/storage/ice1/2/1/gmat3/research/W2"
export W2_CODE="${W2_ROOT}/code"
cd "${W2_CODE}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export W2_OUT="${W2_ROOT}" A_BACKBONE=olmo2-7b PYTHONPATH="${W2_CODE}" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
"${PY}" -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== ${SLURM_JOB_NAME:-} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l) args: JOB=${JOB:-} RUNS=${RUNS:-} GATES=${GATES:-} EXPAND=${EXPAND:-} ==="
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
git describe --exact-match --tags HEAD 2>/dev/null | grep -qE '^research-W2-(design-frozen|deviation)-' || { echo "HEAD is not at a W2 frozen or deviation tag; refusing"; exit 1; }
