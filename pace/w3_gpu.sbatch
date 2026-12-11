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
# Submitted by pace/w3_submit_chain.sh only. W3_MODE=smoke (W3_LIMIT pairs) or main (W3_JOB=a|b); W3_MODELS colon-
# separated. Every mode runs at the freeze tag's own commit. The main jobs need gates/gate.json with pass true (and
# run_secondary true for job b) written for that commit; otherwise they exit 0 without work.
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
# pip's CUDA libraries before any module's (the nvJitLink clash pace/_common.sh activate_serve works around)
NV=$("${PY}" -c 'import os, nvidia.nvjitlink as m; print(os.path.join(list(m.__path__)[0], "lib"))' 2>/dev/null || true)
[[ -z "${NV}" ]] || export LD_LIBRARY_PATH="${NV}:${LD_LIBRARY_PATH:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
[[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "HEAD is not the freeze tag ${TAG}: refused"; exit 2; }
EXTRA=()
if [[ "${W3_MODE}" == "smoke" ]]; then
  EXTRA+=(--limit "${W3_LIMIT:?}")
else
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
