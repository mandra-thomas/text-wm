#!/bin/bash
#SBATCH --job-name=X2N-gpu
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
#SBATCH --output=logs/X2N_gpu_%j.out
#SBATCH --error=logs/X2N_gpu_%j.err
#
# X2N scoring (notes/research/x2n_name_design.md), L40S only. X2N_MODELS=qwen3-8b:... ; every naming condition (a, b,
# c, d) per model in one job; X2N_LIMIT for the smoke. The full run needs gates/smoke_gate.json with pass true, the
# four items and few-shot SHA-256s, every requested model, and the freeze tag's commit.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
R=/storage/ice1/2/1/gmat3/research/X2N
mkdir -p logs
TAG=$(git describe --tags --match 'research-X2N-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no X2N freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${X2N_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  python3 - "${R}/gates/smoke_gate.json" "${R}/items" "${X2N_MODELS}" "${TAG_COMMIT}" <<'PY' || { echo "X2N smoke gate missing, failed, from another commit or files, or a model not smoked: refused"; exit 2; }
import json, sys
from pathlib import Path
g = json.load(open(sys.argv[1])); d = Path(sys.argv[2])
shas = {n: {"items": (d / f"items_x2n_{n}.sha256").read_text().strip(),
            "fewshot": (d / f"fewshot_x2n_{n}.sha256").read_text().strip()} for n in "abcd"}
asked = [m for m in sys.argv[3].split(":") if m]
ok = (g.get("pass") is True and g.get("sha256") == shas and set(asked) <= set(g.get("models", []))
      and g.get("commit") == sys.argv[4])
sys.exit(0 if ok else 1)
PY
fi
python3 -m wf.research.x2n.frozen --check "${R}/items" || { echo "X2N files differ from frozen.json: refused"; exit 2; }
echo "=== X2N [${X2N_MODELS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${X2N_LIMIT:-}" ]] && EXTRA+=(--limit "${X2N_LIMIT}")
rc=0
for m in ${X2N_MODELS//:/ }; do
  for n in a b c d; do
    python -m wf.research.x2n.score --model "${m}" --naming "${n}" --items "${R}/items/items_x2n_${n}.jsonl" \
      --items-sha "$(cat "${R}/items/items_x2n_${n}.sha256")" --fewshot "${R}/items/fewshot_x2n_${n}.json" \
      --fewshot-sha "$(cat "${R}/items/fewshot_x2n_${n}.sha256")" --out-root "${R}" ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
  done
done
echo "=== X2N END $(date) rc=${rc} ==="
exit ${rc}
