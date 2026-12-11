#!/bin/bash
#SBATCH --job-name=F1-gpu
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --constraint=gpu-l40s
#SBATCH --output=/storage/ice1/2/1/gmat3/research/F1/logs/F1-gpu_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/F1/logs/F1-gpu_%j.err
#
# All of F1's GPU work in one job (notes/research/f1_coherence_design.md, section 12): smoke, gate, main run.
#   cd /storage/ice1/2/1/gmat3/research/F1/code && sbatch -A coc -q coc-ice -p ice-gpu --export=ALL pace/f1_gpu.sbatch
#   1. smoke   the first 8 worlds, every model
#   2. gate    wf.research.f1c.gate, the only writer of gates/smoke_gate.json; if it fails the job ends here (exit 3)
#   3. main    every item, every model; each score is saved as it is made
# A resubmission (one allowed, infrastructure failures only) finds the passed gate of this commit and these items, skips
# steps 1 and 2, and resumes the main run from the saved scores. Nothing runs except at the freeze tag's own commit.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F1
MODELS="qwen3-8b olmo2-7b-instruct llama3.1-8b mistral-7b-v0.3"
SMOKE_WORLDS=8
MAIN_LIMIT_H=3.6     # of this job's 4 h, what the main run may use; the gate needs the projection under 80% of it
cd "${ROOT}/code"
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} set: refused"; exit 2; }; done
# X2's environment, the same way (pip-bundled CUDA libraries first on LD_LIBRARY_PATH)
# shellcheck disable=SC1091
source "${ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
activate_serve
PY="${SERVE_ENV}/bin/python"
ITEMS="${ROOT}/items/items_f1.jsonl"
SHA=$(cat "${ROOT}/items/items_f1.sha256")
[[ "$(sha256sum "${ITEMS}" | cut -d' ' -f1)" == "${SHA}" ]] || { echo "items SHA-256 mismatch: refused"; exit 2; }
TAG=$(git describe --tags --match 'research-F1-design-frozen-*' --abbrev=0 HEAD) || { echo "no F1 freeze tag: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "not at ${TAG}: refused"; exit 2; }
echo "=== F1 START $(date) host=$(hostname) tag=${TAG} commit=${TAG_COMMIT} job=${SLURM_JOB_ID:-} items=${SHA} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v; assert "L40S" in torch.cuda.get_device_name(0)'

score() {  # score [extra arguments]: every model in turn; a model that fails does not stop the others
  local rc=0 m
  for m in ${MODELS}; do
    echo "--- ${m} $* $(date)"
    "${PY}" -m wf.research.f1c.score --model "${m}" --items "${ITEMS}" --items-sha "${SHA}" --out-root "${ROOT}" "$@" || rc=1
  done
  return ${rc}
}

GATE="${ROOT}/gates/smoke_gate.json"
gate_passed() {
  "${PY}" - "${GATE}" "${SHA}" "${TAG_COMMIT}" <<'PY'
import json, os, sys
p, sha, commit = sys.argv[1:]
g = json.load(open(p)) if os.path.exists(p) else {}
sys.exit(0 if g.get("pass") is True and g.get("items_sha256") == sha and g.get("commit") == commit else 1)
PY
}

if gate_passed; then
  echo "this commit and these items already have a passed gate: smoke skipped"
else
  score --limit "${SMOKE_WORLDS}" || echo "a model failed in the smoke; the gate decides"
  "${PY}" -m wf.research.f1c.gate --smoke-root "${ROOT}" --items "${ITEMS}" --items-sha "${SHA}" \
    --limit "${SMOKE_WORLDS}" --groups "${MODELS// /:}" --job-limit-h "${MAIN_LIMIT_H}" --cap-left-h 4.5 \
    --commit "${TAG_COMMIT}" --out "${GATE}" || echo "the gate did not pass"
  gate_passed || { echo "=== F1 STOPPED BY THE SMOKE GATE $(date): no main run ==="; exit 3; }
fi
rc=0
score || rc=1
echo "=== F1 END $(date) rc=${rc} ==="
exit ${rc}
