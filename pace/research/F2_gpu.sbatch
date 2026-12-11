#!/bin/bash
#SBATCH --job-name=F2-gpu
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#
# F2 scoring (notes/research/F2_cuefree_design.md, section 11). L40S only, serve2 stack, the X2 scorer loop.
#   F2_MODE=smoke  F2_MODELS=a:b:c:d  F2_LIMIT=10   -> F2/smoke/chat/<model>/   (-t 0:20:00)
#   F2_MODE=main   F2_MODELS=a:b                     -> F2/runs/chat/<model>/   (needs gates/smoke_gate.json pass; -t 1:20:00)
# Submit with: F2_MODE=... F2_MODELS=... sbatch --export=ALL -A coc -q coc-ice -p ice-gpu -t H:MM F2_gpu.sbatch
# The checkout must be clean and at the commit of the newest research-F2-design-frozen-* tag at or below HEAD.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F2
CODE=${ROOT}/code
case "${F2_MODE:?}" in smoke|main) ;; *) echo "F2_MODE must be smoke or main: refused"; exit 2 ;; esac
if [[ "${F2_MODE}" == smoke && ! "${F2_LIMIT:-}" =~ ^[1-9][0-9]*$ ]]; then echo "smoke needs F2_LIMIT >= 1: refused"; exit 2; fi
cd "${CODE}"
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"   # refuses mock variables; sets PYTHONPATH and caches
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
activate_serve                      # serve2 on PATH, pip-bundled CUDA libraries first (as X2)
ITEMS=${ROOT}/items/items_f2.jsonl
SHA=$(cat "${ROOT}/items/items_f2.sha256")
echo "=== F2 ${F2_MODE:?} [${F2_MODELS:?}] START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) ==="
echo "args: F2_MODE=${F2_MODE} F2_MODELS=${F2_MODELS} F2_LIMIT=${F2_LIMIT:-} items_sha=${SHA}"
TAG=$(git describe --tags --match 'research-F2-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no F2 freeze tag: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "$(git rev-list -n 1 "${TAG}")" ]] || { echo "HEAD is not the freeze tag ${TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
[[ "$(sha256sum "${ITEMS}" | cut -d' ' -f1)" == "${SHA}" ]] || { echo "items SHA-256 mismatch: refused"; exit 2; }
if [[ "${F2_MODE}" == "main" ]]; then
  if ! python - "${ROOT}/gates/smoke_gate.json" "${SHA}" "${F2_MODELS}" "$(git rev-parse HEAD)" <<'PY'
import json, sys
try:
    g = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
asked = [m for m in sys.argv[3].split(":") if m]
ok = (g.get("pass") is True and g.get("items_sha256") == sys.argv[2] and set(asked) <= set(g.get("chat_models", []))
      and g.get("commit") == sys.argv[4])
sys.exit(0 if ok else 1)
PY
  then echo "smoke gate absent, failed, for other items/commit, or a model not smoked: no work done"; exit 0; fi
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
if [[ "${F2_MODE}" == "smoke" ]]; then EXTRA=(--limit "${F2_LIMIT}"); else EXTRA=(--smoke-gate "${ROOT}/gates/smoke_gate.json"); fi
rc=0
for m in ${F2_MODELS//:/ }; do
  echo "--- ${m} $(date)"
  python -m wf.research.f2.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" \
    --cue-gate "${ROOT}/gates/cue_gate.json" --out-root "${ROOT}" "${EXTRA[@]}" || rc=1
done
echo "=== F2 ${F2_MODE} END $(date) rc=${rc} ==="
exit ${rc}
