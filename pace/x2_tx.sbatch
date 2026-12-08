#!/bin/bash
#SBATCH --job-name=X2tx-gpu
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X2tx_gpu_%j.out
#SBATCH --error=logs/X2tx_gpu_%j.err
#
# X2-D1, the raw-transcript arm (notes/research/x2_d1_tx_design.md), L40S only. X2TX_MODELS=qwen3-8b:..., both item
# sets in one job (TextWorld, then ALFWorld's one-object put-form stratum); X2TX_LIMIT for the smoke. The full run needs
# gates/smoke_gate_tx.json with pass true, both items SHA-256s, every requested model, and the arm's freeze tag commit.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
X2_ROOT=/storage/ice1/2/1/gmat3/research/X2
mkdir -p logs
# Freeze guard, as X2's (x2_design.md section 8) with the arm's own tag: smoke at the tag; full run at the tag or a
# notes-only descendant, with the gate from the tag's commit.
TAG=$(git describe --tags --match 'research-X2-D1-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no X2-D1 freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${X2TX_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  python3 - "${X2_ROOT}/gates/smoke_gate_tx.json" "$(cat "${X2_ROOT}/items/items_x2_textworld.sha256")" \
    "$(cat "${X2_ROOT}/items/items_x2_alfworld.sha256")" "${X2TX_MODELS}" "${TAG_COMMIT}" <<'PY' || { echo "tx smoke gate missing, failed, from another commit or items, or a model not smoked: refused"; exit 2; }
import json, sys
g = json.load(open(sys.argv[1]))
asked = [m for m in sys.argv[4].split(":") if m]
ok = (g.get("pass") is True and g.get("items_sha256") == {"textworld": sys.argv[2], "alfworld": sys.argv[3]}
      and set(asked) <= set(g.get("models", [])) and g.get("commit") == sys.argv[5])
sys.exit(0 if ok else 1)
PY
fi
echo "=== X2-D1 tx [${X2TX_MODELS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${X2TX_LIMIT:-}" ]] && EXTRA+=(--limit "${X2TX_LIMIT}")
rc=0
for m in ${X2TX_MODELS//:/ }; do
  for env in textworld alfworld; do
    python -m wf.research.x2.score_tx --model "${m}" --env "${env}" --items "${X2_ROOT}/items/items_x2_${env}.jsonl" \
      --items-sha "$(cat "${X2_ROOT}/items/items_x2_${env}.sha256")" --out-root "${X2_ROOT}/${env}" \
      ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
  done
done
echo "=== X2-D1 tx END $(date) rc=${rc} ==="
exit ${rc}
