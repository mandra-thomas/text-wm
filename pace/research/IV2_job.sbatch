#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
# IV2 (notes/research/interp_v2_design.md): one job runs one IV2 stage for one model. Submitted only by
# pace/research/IV2_submit.sh, which sets -A, -q, -p, --gres, --constraint, --time, --mem, --nice, --deadline, the job
# name and the environment below:
#   IV2_CODE   the immutable execution checkout (/storage/ice1/2/1/gmat3/research/IV2/exec/<tag>), at a research-IV2-* tag
#   IV2_ROOT   outputs (/storage/ice1/2/1/gmat3/research/IV2/runs)
#   IV2_MODEL  roster tag; IV2_STAGE smoke | all | analysis
# Every stage is resumable (per-unit appends and per-shard files, atomic DONE markers); a rerun after a timeout resumes.
set -euo pipefail
CODE="${IV2_CODE:?}"; ROOT="${IV2_ROOT:?}"; MODEL="${IV2_MODEL:?}"; STAGE="${IV2_STAGE:?}"
cd "${CODE}"
git describe --exact-match --tags HEAD | grep -qE '^research-IV2-' || { echo "not at a research-IV2-* tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=normal)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export PYTHONPATH="${CODE}"
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.iv2.frozen --check
echo "=== IV2 ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) job=${SLURM_JOB_ID:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
case "${STAGE}" in
  smoke)    python -m wf.research.iv2.stages --stage smoke --model "${MODEL}" --root "${ROOT}" ;;
  all)      python -m wf.research.iv2.stages --stage all --model "${MODEL}" --root "${ROOT}" ;;
  analysis) python -m wf.research.iv2.analysis --model "${MODEL}" --root "${ROOT}" ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== IV2 ${STAGE} ${MODEL} END $(date) ==="
