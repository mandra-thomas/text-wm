#!/bin/bash
#SBATCH --job-name=FM-gpu
#SBATCH --no-requeue
#SBATCH --nice=900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#
# FM scoring (notes/research/FM_design.md). Submit from the ICE checkout at the freeze tag with explicit -t (the
# limits in wf/research/fm/design.py JOBS) and -A coc -q coc-ice -p ice-gpu. Variables, set before the command
# (never inside --export, whose values Slurm cuts at commas):
#   FM_MODELS  colon-separated model keys
#   FM_STAGE   smoke | 1 | 2
#   smoke: scores every cell of both stages on the first SMOKE_PAIRS pairs, then runs the gate (wf.research.fm.gate),
#          which writes gates/gate.json; the job's exit code is the gate's (non-zero: dependents never start).
#   1, 2:  need gates/gate.json with pass true from the tag's commit; stage 2 also needs analysis/expand.json with
#          expand true. Otherwise the job does no work.
# L40S only: every time limit is sized from L40S rates, and a model's stages must share one GPU type.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
# shellcheck disable=SC1091
source "${FM_ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ITEMS="${FM_ROOT}/items/items_fm.jsonl"
SHA=$(cat "${FM_ROOT}/items/items_fm.sha256")
STAGE="${FM_STAGE:?}"
echo "=== FM ${STAGE} [${FM_MODELS:?}] START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) ==="
echo "args: FM_STAGE=${STAGE} FM_MODELS=${FM_MODELS} ITEMS=${ITEMS} SHA=${SHA}"
# Freeze guard: the smoke runs at the tag itself; later stages at the tag or a descendant that changes only notes/.
TAG=$(git describe --tags --match 'research-FM-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no FM freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ "${STAGE}" == "smoke" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  python3 - "${FM_ROOT}/gates/gate.json" "${SHA}" "${TAG_COMMIT}" <<'PY' || { echo "GATE absent, failed, or not from the tag's commit: no work done"; exit 0; }
import json, sys
g = json.load(open(sys.argv[1]))
sys.exit(0 if g.get("pass") is True and g.get("items_sha256") == sys.argv[2] and g.get("commit") == sys.argv[3] else 1)
PY
  if [[ "${STAGE}" == "2" ]]; then
    python3 - "${FM_ROOT}/analysis/expand.json" <<'PY' || { echo "expansion rule did not pass (analysis/expand.json): no work done"; exit 0; }
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("expand") is True else 1)
PY
  fi
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
rc=0
for m in ${FM_MODELS//:/ }; do
  if [[ "${STAGE}" == "smoke" ]]; then
    for st in 1 2; do
      python -m wf.research.fm.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${FM_ROOT}" \
        --stage "${st}" --limit "$(python -c 'from wf.research.fm.design import SMOKE_PAIRS; print(SMOKE_PAIRS)')" || rc=1
    done
  else
    python -m wf.research.fm.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${FM_ROOT}" \
      --stage "${STAGE}" || rc=1
  fi
done
if [[ "${STAGE}" == "smoke" ]]; then
  mkdir -p "${FM_ROOT}/gates"
  python -m wf.research.fm.gate --smoke "${FM_ROOT}/smoke" --items "${ITEMS}" --items-sha "${SHA}" \
    --limit "$(python -c 'from wf.research.fm.design import SMOKE_PAIRS; print(SMOKE_PAIRS)')" --commit "${TAG_COMMIT}" \
    --x2-runs /storage/ice1/2/1/gmat3/research/X2/textworld/runs/chat --out "${FM_ROOT}/gates/gate.json" || rc=1
fi
echo "=== FM ${STAGE} END $(date) rc=${rc} ==="
exit ${rc}
