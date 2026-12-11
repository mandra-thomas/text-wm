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
#   1, 2:  need gates/gate.json with pass true from this commit; stage 2 also needs analysis/expand.json with expand
#          true, and scores the cells of its mode. Otherwise the job does no work.
# Every stage runs at the freeze tag's commit exactly (the scorer refuses to resume under another commit), so the ICE
# checkout is never moved during the chain; notes are committed on GitHub only. The items' SHA-256 is the tag's
# (wf/research/fm/frozen.json). L40S only.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
# shellcheck disable=SC1091
source "${FM_ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ITEMS="${FM_ROOT}/items/items_fm.jsonl"
SHA=$(python3 -c "import json;print(json.load(open('wf/research/fm/frozen.json'))['items_sha256'])")
STAGE="${FM_STAGE:?}"
echo "=== FM ${STAGE} [${FM_MODELS:?}] START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) ==="
echo "args: FM_STAGE=${STAGE} FM_MODELS=${FM_MODELS} ITEMS=${ITEMS} SHA=${SHA}"
TAG=$(git describe --tags --match 'research-FM-design-frozen-*' --exact-match HEAD 2>/dev/null) || { echo "HEAD is not an FM freeze tag: refused"; exit 2; }
TAG_COMMIT=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
MODE=full
if [[ "${STAGE}" != "smoke" ]]; then
  python3 - "${FM_ROOT}/gates/gate.json" "${SHA}" "${TAG_COMMIT}" <<'PY' || { echo "GATE absent, failed, or not from the tag's commit: no work done"; exit 0; }
import json, sys
g = json.load(open(sys.argv[1]))
sys.exit(0 if g.get("pass") is True and g.get("items_sha256") == sys.argv[2] and g.get("commit") == sys.argv[3] else 1)
PY
  if [[ "${STAGE}" == "2" ]]; then
    MODE=$(python3 - "${FM_ROOT}/analysis/expand.json" <<'PY'
import json, sys
try:
    e = json.load(open(sys.argv[1]))
    print(e["mode"] if e.get("expand") is True and e.get("mode") in ("full", "chat") else "none")
except Exception:
    print("none")
PY
)
    [[ "${MODE}" != "none" ]] || { echo "expansion rule did not pass (analysis/expand.json): no work done"; exit 0; }
    echo "expansion mode: ${MODE}"
  fi
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
LIMIT=$(python -c 'from wf.research.fm.design import SMOKE_PAIRS; print(SMOKE_PAIRS)')
if [[ "${STAGE}" == "smoke" ]]; then ARGS=(--stage 0 --limit "${LIMIT}"); else ARGS=(--stage "${STAGE}" --mode "${MODE}"); fi
rc=0
for m in ${FM_MODELS//:/ }; do
  python -m wf.research.fm.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${FM_ROOT}" "${ARGS[@]}" || rc=1
done
if [[ "${STAGE}" == "smoke" ]]; then
  mkdir -p "${FM_ROOT}/gates"
  python -m wf.research.fm.gate --smoke "${FM_ROOT}/smoke" --items "${ITEMS}" --items-sha "${SHA}" \
    --limit "${LIMIT}" --commit "${TAG_COMMIT}" \
    --x2-runs /storage/ice1/2/1/gmat3/research/X2/textworld/runs/chat --out "${FM_ROOT}/gates/gate.json" || rc=1
fi
echo "=== FM ${STAGE} END $(date) rc=${rc} ==="
exit ${rc}
