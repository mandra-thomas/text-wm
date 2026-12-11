#!/bin/bash
#SBATCH --job-name=F3b-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --time=0:55:00
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/F3b_gpu_%j.out
#SBATCH --error=logs/F3b_gpu_%j.err
# F3b scoring (notes/research/F3b_location_design.md): all arms, integrity checks and both stages in one job. At the tag only.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
F3=/storage/ice1/2/1/gmat3/research/F3
I=/storage/ice1/2/1/gmat3/research/X2/items
mkdir -p logs
TAG=$(git describe --tags --match 'research-F3b-design-frozen-*' --abbrev=0 HEAD) || { echo "no F3b freeze tag: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "$(git rev-list -n 1 "${TAG}")" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean checkout of ${TAG}: refused"; exit 2; }
echo "=== F3b START $(date) host=$(hostname) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
nvidia-smi --query-gpu=name --format=csv,noheader
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print(v); assert v == ("2.14.1+cu126", "5.23.0"), v'
rc=0
for arm in qwen_block olmo qwen_plain; do  # one process per arm: a crash in one does not stop the others
echo "--- ${arm} $(date)"
python -m wf.research.f3b.score --arms "${arm}" --tw-items "$I/items_x2_textworld.jsonl" --tw-sha "$(cat $I/items_x2_textworld.sha256)" \
  --alf-items "$I/items_x2_alfworld.jsonl" --alf-sha "$(cat $I/items_x2_alfworld.sha256)" --f3-root "$F3" --out-root "$F3/f3b" || rc=1
done
echo "=== F3b END $(date) rc=${rc} ==="
exit ${rc}
