#!/bin/bash
#SBATCH --job-name=F3-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/F3_cpu_%j.out
#SBATCH --error=logs/F3_cpu_%j.err
#
# F3 CPU steps (notes/research/F3_belief_design.md section 8). F3_MODE=gate (single writer of gates/gate.json; always
# exits 0 when it ran, downstream jobs read "pass") or F3_MODE=analyse (analysis/metrics.json, report.md, SHA256SUMS).
#   F3_MODE=gate F3_ARMS=qwen_block:qwen_plain:olmo sbatch --export=ALL -A coc -q coc-ice -p ice-cpu -t 0:15:00 ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
F3_ROOT=/storage/ice1/2/1/gmat3/research/F3
X2_ROOT=/storage/ice1/2/1/gmat3/research/X2
X2_ITEMS=${X2_ROOT}/items
TW_SHA=$(cat "${X2_ITEMS}/items_x2_textworld.sha256")
ALF_SHA=$(cat "${X2_ITEMS}/items_x2_alfworld.sha256")
PROBES_SHA=$(cat pace/research/F3_probes.sha256)
mkdir -p "${F3_ROOT}/gates" "${F3_ROOT}/analysis" logs
TAG=$(git describe --tags --match 'research-F3-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no F3 freeze tag"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
# The same freeze guard as F3_gpu.sbatch: the tag, or a descendant that changes only notes/.
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
[[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
echo "=== F3 ${F3_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
activate_serve
ARMS_CSV=$(echo "${F3_ARMS:-qwen_block:qwen_plain:olmo}" | tr ':' ',')
case "${F3_MODE}" in
  gate)
    python -m wf.research.f3.gate --smoke-root "${F3_ROOT}/smoke" --tw-items "${X2_ITEMS}/items_x2_textworld.jsonl" \
      --tw-sha "${TW_SHA}" --alf-items "${X2_ITEMS}/items_x2_alfworld.jsonl" --alf-sha "${ALF_SHA}" \
      --arms "${ARMS_CSV}" --commit "${TAG_COMMIT}" --probes-sha "${PROBES_SHA}" --x2-root "${X2_ROOT}" \
      --limit 8 --wall-min 65 --out "${F3_ROOT}/gates/gate.json"
    ;;
  analyse)
    python -m wf.research.f3.analysis --tw-items "${X2_ITEMS}/items_x2_textworld.jsonl" --tw-sha "${TW_SHA}" \
      --alf-items "${X2_ITEMS}/items_x2_alfworld.jsonl" --alf-sha "${ALF_SHA}" --root "${F3_ROOT}" \
      --x2-root "${X2_ROOT}" --out "${F3_ROOT}/analysis" --arms "${ARMS_CSV}" --gate "${F3_ROOT}/gates/gate.json" \
      --probes-sha "${PROBES_SHA}" --commits "${TAG_COMMIT},$(git rev-parse HEAD)" --tag "${TAG}"
    ;;
  *) echo "unknown F3_MODE ${F3_MODE}" >&2; exit 2 ;;
esac
echo "=== F3 ${F3_MODE} END $(date) ==="
