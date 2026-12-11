#!/bin/bash
#SBATCH --job-name=W3-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W3/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W3/logs/%x_%j.err
#
# W3 scoring (notes/research/W3_oracle_info_design.md, section 9), L40S only.
#   W3_MODE=smoke W3_MODELS=qwen3-8b:... W3_LIMIT=6   sbatch ... pace/w3_gpu.sbatch   (at the freeze tag's commit)
#   W3_MODE=main  W3_MODELS=qwen3-8b:... W3_JOB=a|b   sbatch ... pace/w3_gpu.sbatch   (needs gates/gate.json)
# The main run needs gates/gate.json with pass true (and run_secondary true for job b), written at the tag's commit.
set -euo pipefail
CODE=/storage/ice1/2/1/gmat3/research/W3/code
R=/storage/ice1/2/1/gmat3/research/W3
X2=/storage/ice1/2/1/gmat3/research/X2
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=${CODE}
export XDG_CACHE_HOME=${R}/.cache TOKENIZERS_PARALLELISM=false
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} set: refused"; exit 2; }; done
mkdir -p "${R}/logs" "${R}/.cache"
cd "${CODE}"
TAG=$(git describe --tags --match 'research-W3-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no W3 freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain)" ]] || { echo "working tree not clean: refused"; exit 2; }
echo "=== W3 ${W3_MODE:?} models=${W3_MODELS:?} job=${W3_JOB:-} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
if [[ "${W3_MODE}" == "smoke" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
  EXTRA+=(--limit "${W3_LIMIT:?}")
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  "${PY}" - "${R}/gates/gate.json" "${W3_MODELS}" "${W3_JOB:?}" "${TAG_COMMIT}" <<'PYEOF' || { echo "W3 gate missing, failed, from another commit, or not covering this job: no work done"; exit 0; }
import json, sys
g = json.load(open(sys.argv[1]))
asked, job, commit = [m for m in sys.argv[2].split(":") if m], sys.argv[3], sys.argv[4]
ok = g.get("pass") is True and g.get("commit") == commit and set(asked) <= set(g.get("models", {}).get(f"job_{job}", []))
if job == "b":
    ok = ok and g.get("run_secondary") is True
sys.exit(0 if ok else 1)
PYEOF
fi
ITEMS=${X2}/items/items_x2_textworld.jsonl
SHA=$(cat "${X2}/items/items_x2_textworld.sha256" | awk '{print $1}')
rc=0
for m in ${W3_MODELS//:/ }; do
  "${PY}" -m wf.research.w3.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${R}" ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
done
echo "=== W3 END $(date) rc=${rc} ==="
exit ${rc}
