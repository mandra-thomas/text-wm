#!/bin/bash
#SBATCH --job-name=X2-gpu
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X2_gpu_%j.out
#SBATCH --error=logs/X2_gpu_%j.err
#
# X2 scoring (notes/research/x2_design.md), L40S only; submit with --nice=1000. X2_ENV=textworld|alfworld,
# X2_MODELS=qwen3-8b:llama3.1-8b:..., X2_LIMIT for the smoke. The full run needs gates/smoke_gate_<env>.json with pass
# true, this environment's items SHA-256, and every requested model listed. Weights only from the shared cache.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
X2_ROOT=/storage/ice1/2/1/gmat3/research/X2
ENV="${X2_ENV:?}"
ITEMS="${X2_ROOT}/items/items_x2_${ENV}.jsonl"
SHA=$(cat "${X2_ROOT}/items/items_x2_${ENV}.sha256")
mkdir -p logs
# Freeze guard (x2_design.md section 8; confirming check N2). TAG is the nearest X2 freeze tag at or below HEAD.
# The smoke runs at the tag itself. The full run runs at the tag or at a descendant whose diff from the tag touches
# only notes/ (the committed smoke readout); the smoke gate must come from the tag's commit.
TAG=$(git describe --tags --match 'research-X2-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no X2 freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${X2_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/ (${OUTSIDE//$'\n'/ }): refused"; exit 2; }
  fi
  python3 - "${X2_ROOT}/gates/smoke_gate_${ENV}.json" "${SHA}" "${X2_MODELS}" "${TAG_COMMIT}" <<'PY' || { echo "smoke gate missing, failed, not from the freeze tag's commit, or a model not smoked: refused"; exit 2; }
import json, sys
g = json.load(open(sys.argv[1]))
asked = [m for m in sys.argv[3].split(":") if m]
ok = (g.get("pass") is True and g.get("items_sha256") == sys.argv[2] and set(asked) <= set(g.get("chat_models", []))
      and g.get("commit") == sys.argv[4])
sys.exit(0 if ok else 1)
PY
fi
echo "=== X2 ${ENV} [${X2_MODELS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${X2_LIMIT:-}" ]] && EXTRA+=(--limit "${X2_LIMIT}")
rc=0
for m in ${X2_MODELS//:/ }; do
  python -m wf.research.x2.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${X2_ROOT}/${ENV}" \
    ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
done
echo "=== X2 ${ENV} END $(date) rc=${rc} ==="
exit ${rc}
