#!/bin/bash
#SBATCH --job-name=F3-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/F3_gpu_%j.out
#SBATCH --error=logs/F3_gpu_%j.err
#
# F3 scoring (notes/research/F3_belief_design.md section 8). L40S only (X2's measured rates and stack; the chat arms
# must reproduce X2's stored scores). Submit from the F3 checkout with variables BEFORE the command (no commas in
# --export):
#   F3_ARMS=qwen_block:qwen_plain:olmo F3_LIMIT=8 sbatch --export=ALL -A coc -q coc-ice -p ice-gpu -t 0:15:00 ...  (smoke)
#   F3_ARMS=olmo F3_GATE=.../gates/gate.json sbatch --export=ALL -A coc -q coc-ice -p ice-gpu -t 1:05:00 ...      (main)
# A main job does no work (exit 0) unless the gate file exists, says "pass": true, comes from the freeze tag's commit,
# lists every requested arm and carries this run's item and probe SHA-256s.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
F3_ROOT=/storage/ice1/2/1/gmat3/research/F3
X2_ITEMS=/storage/ice1/2/1/gmat3/research/X2/items
TW_SHA=$(cat "${X2_ITEMS}/items_x2_textworld.sha256")
ALF_SHA=$(cat "${X2_ITEMS}/items_x2_alfworld.sha256")
PROBES_SHA=$(cat pace/research/F3_probes.sha256)
mkdir -p logs
TAG=$(git describe --tags --match 'research-F3-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no F3 freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${F3_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  GATE="${F3_GATE:?F3_GATE must be set for a main run}"
  if [[ ! -f "${GATE}" ]]; then echo "gate ${GATE} absent: no work done"; exit 0; fi
  if ! python3 - "${GATE}" "${F3_ARMS}" "${TAG_COMMIT}" "${TW_SHA}" "${ALF_SHA}" "${PROBES_SHA}" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
asked = [a for a in sys.argv[2].split(":") if a]
ok = (g.get("pass") is True and g.get("commit") == sys.argv[3] and set(asked) <= set(g.get("arms", []))
      and g.get("items_sha256") == {"textworld": sys.argv[4], "alfworld": sys.argv[5]} and g.get("probes_sha256") == sys.argv[6])
print("gate check:", ok, g.get("problems", [])[:5])
sys.exit(0 if ok else 1)
PY
  then echo "gate not passing, or not for this commit, arms, items or probes: no work done"; exit 0; fi
fi
echo "=== F3 [${F3_ARMS:?}] limit=${F3_LIMIT:-full} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${F3_LIMIT:-}" ]] && EXTRA+=(--limit "${F3_LIMIT}")
rc=0
for arm in ${F3_ARMS//:/ }; do
  echo "--- ${arm} $(date)"
  python -m wf.research.f3.score --arm "${arm}" --tw-items "${X2_ITEMS}/items_x2_textworld.jsonl" --tw-sha "${TW_SHA}" \
    --alf-items "${X2_ITEMS}/items_x2_alfworld.jsonl" --alf-sha "${ALF_SHA}" --out-root "${F3_ROOT}" \
    --probes-sha "${PROBES_SHA}" ${EXTRA[@]+"${EXTRA[@]}"} || rc=1
done
echo "=== F3 END $(date) rc=${rc} ==="
exit ${rc}
