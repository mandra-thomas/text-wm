#!/bin/bash
#SBATCH --job-name=F1-gpu
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/F1_gpu_%j.out
#SBATCH --error=logs/F1_gpu_%j.err
#
# F1 scoring (notes/research/f1_coherence_design.md, section 12). Submit from the ICE checkout at the freeze tag:
#   F1_MODELS=qwen3-8b:llama3.1-8b [F1_LIMIT=10] sbatch -A coc -q coc-ice -p ice-gpu -t H:MM:SS --export=ALL pace/f1_gpu.sbatch
# F1_LIMIT set: the smoke (first F1_LIMIT worlds), at the freeze tag's commit exactly.
# F1_LIMIT unset: the main run; it needs gates/smoke_gate.json with pass true, this items SHA-256, the tag's commit,
# and every requested model listed; otherwise it does no work.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F1
cd "${ROOT}/code"
# X2's environment, the same way (pip-bundled CUDA libraries first on LD_LIBRARY_PATH)
# shellcheck disable=SC1091
source "${ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
activate_serve
PY="${SERVE_ENV}/bin/python"
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} set: refused"; exit 2; }; done
ITEMS="${ROOT}/items/items_f1.jsonl"
SHA=$(cat "${ROOT}/items/items_f1.sha256")
[[ "$(sha256sum "${ITEMS}" | cut -d' ' -f1)" == "${SHA}" ]] || { echo "items SHA-256 mismatch: refused"; exit 2; }
TAG=$(git describe --tags --match 'research-F1-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no F1 freeze tag: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${F1_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at ${TAG}: refused"; exit 2; }
  OUT_ROOT="${ROOT}"
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  "${PY}" - "${ROOT}/gates/smoke_gate.json" "${SHA}" "${F1_MODELS:?}" "${TAG_COMMIT}" <<'PY' || { echo "smoke gate absent, failed, or not matching: no work done"; exit 0; }
import json, sys
g = json.load(open(sys.argv[1]))
asked = [m for m in sys.argv[3].split(":") if m]
ok = (g.get("pass") is True and g.get("items_sha256") == sys.argv[2] and set(asked) <= set(g.get("chat_models", []))
      and g.get("commit") == sys.argv[4])
sys.exit(0 if ok else 1)
PY
  OUT_ROOT="${ROOT}"
fi
echo "=== F1 [${F1_MODELS:?}] limit=${F1_LIMIT:-none} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${F1_LIMIT:-}" ]] && EXTRA+=(--limit "${F1_LIMIT}")
rc=0
for m in ${F1_MODELS//:/ }; do
  echo "--- ${m} $(date)"
  "${PY}" -m wf.research.f1c.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${OUT_ROOT}" \
    ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
done
echo "=== F1 END $(date) rc=${rc} ==="
exit ${rc}
