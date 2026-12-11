#!/bin/bash
#SBATCH --job-name=W3-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W3/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W3/logs/%x_%j.err
#
# W3 CPU steps (notes/research/W3_oracle_info_design.md, section 9): W3_MODE=gate (after the smoke) or W3_MODE=analysis
# (after the main jobs). No GPU.
set -euo pipefail
CODE=/storage/ice1/2/1/gmat3/research/W3/code
R=/storage/ice1/2/1/gmat3/research/W3
X2=/storage/ice1/2/1/gmat3/research/X2
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export PYTHONPATH=${CODE} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${R}/.cache OMP_NUM_THREADS=4
mkdir -p "${R}/logs" "${R}/gates" "${R}/analysis"
cd "${CODE}"
TAG=$(git describe --tags --match 'research-W3-design-frozen-*' --abbrev=0 HEAD) || { echo "no W3 freeze tag: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain)" ]] || { echo "working tree not clean: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "HEAD is not the freeze tag ${TAG}: refused"; exit 2; }
ITEMS=${X2}/items/items_x2_textworld.jsonl
SHA=$(cat "${X2}/items/items_x2_textworld.sha256" | awk '{print $1}')
echo "=== W3 ${W3_MODE:?} START $(date) commit=$(git rev-parse HEAD) tag=${TAG} ==="
if [[ "${W3_MODE}" == "gate" ]]; then
  "${PY}" -m wf.research.w3.gate --root "${R}" --items "${ITEMS}" --items-sha "${SHA}" --x2-root "${X2}" \
    --commit "${TAG_COMMIT}" --limit "${W3_LIMIT:?}" --wall-a "${W3_WALL_A:?}" --wall-b "${W3_WALL_B:?}" --out "${R}/gates/gate.json"
elif [[ "${W3_MODE}" == "analysis" ]]; then
  "${PY}" -m wf.research.w3.analysis --items "${ITEMS}" --items-sha "${SHA}" --root "${R}" --x2-root "${X2}" --commit "${TAG_COMMIT}" --out "${R}/analysis"
  cat "${R}/analysis/report.md"
else
  echo "unknown W3_MODE"; exit 2
fi
echo "=== W3 END $(date) ==="
