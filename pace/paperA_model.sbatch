#!/bin/bash
#SBATCH --job-name=PA67-model
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=ice-gpu
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PA67/logs/model_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PA67/logs/model_%j.err
#
# One model (PA_MODEL) of one tier (PA_TIER): practice partition and gates first (neutral line only), then Study 6
# scoring and Study 7 generations (wf/paperA/run.py). Resumable: a rerun skips every saved score and generation and
# ends at once if runs/<model>/DONE exists. The submit helper sets --constraint, --mem and --time per model
# (wf.paperA.models.gpu_constraint / job_mem). Stronger models are not in the shared cache: their pinned snapshot is
# downloaded to node-local disk and hashed against the committed manifest first (wave B route A), and removed at exit.
source "${PA_CODE:-/storage/ice1/2/1/gmat3/research/PA67/code}/pace/paperA_env.sh"
gate_pass "${PA_ROOT}/gates/data_gate.json" || { echo "data gate not passed"; exit 1; }
M="${PA_MODEL:?}"; T="${PA_TIER:?}"
serve2_check
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LOCAL=""
cleanup() { [[ -n "${LOCAL}" && -d "${LOCAL}" ]] && rm -rf "${LOCAL:?}"; return 0; }
trap cleanup EXIT
if python -c "import sys; from wf.paperA import models as M; sys.exit(0 if '${M}' in M.NODE_LOCAL else 1)"; then
  W=$(python -c "from wf.paperA import models as M; print(M.weights_tag('${M}'))")
  LOCAL="${TMPDIR:-/tmp}/pa67_hf_${SLURM_JOB_ID:-local}"
  mkdir -p "${LOCAL}"
  export HF_HUB_CACHE="${LOCAL}" HF_XET_CACHE="${LOCAL}/xet" WF_WEIGHTS=local
  export WF_WEIGHTS_RECORD="${PA_ROOT}/logs/prefetch_${M}_${SLURM_JOB_ID:-local}.json"
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
  echo "=== downloading ${W} to ${LOCAL} $(date) ==="
  python -m wf.tools.prefetch_models "${W}" --cache "${LOCAL}" --node-local --out "${WF_WEIGHTS_RECORD}"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "=== download and hash check done $(date) ==="
fi
python -m wf.paperA.run full --model "${M}" --root "${PA_ROOT}" --tier "${T}"
echo "=== PA67 ${M} END $(date) ==="
