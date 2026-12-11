#!/bin/bash
#SBATCH --job-name=F2-cpu
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#
# F2 CPU steps (notes/research/F2_cuefree_design.md, section 11).
#   F2_MODE=cuegate    cue-only negative control on the items -> gates/cue_gate.json (single writer)
#   F2_MODE=smokegate  smoke readout and gate -> gates/smoke_gate.json (single writer)
#   F2_MODE=analyse    metrics, automatic report and SHA256SUMS -> analysis/
# Submit with: F2_MODE=... sbatch --export=ALL -A coc -q coc-ice -p ice-cpu -t 0:30:00 F2_cpu.sbatch
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F2
CODE=${ROOT}/code
cd "${CODE}"
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"   # refuses mock variables; sets PYTHONPATH and caches
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
activate_serve
ITEMS=${ROOT}/items/items_f2.jsonl
SHA=$(cat "${ROOT}/items/items_f2.sha256")
MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct
MAIN_JOBS=qwen3-8b:llama3.1-8b,mistral-7b-v0.3:olmo2-7b-instruct
mkdir -p "${ROOT}/gates" "${ROOT}/analysis"
echo "=== F2 ${F2_MODE:?} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
TAG=$(git describe --tags --match 'research-F2-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no F2 freeze tag: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "$(git rev-list -n 1 "${TAG}")" ]] || { echo "HEAD is not the freeze tag ${TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
[[ "$(sha256sum "${ITEMS}" | cut -d' ' -f1)" == "${SHA}" ]] || { echo "items SHA-256 mismatch: refused"; exit 2; }
case "${F2_MODE}" in
  cuegate)
    python -m wf.research.f2.cues --items "${ITEMS}" --items-sha "${SHA}" --out "${ROOT}/gates/cue_gate.json"
    ;;
  smokegate)
    python -m wf.research.f2.smoke_gate "${ROOT}" --items "${ITEMS}" --items-sha "${SHA}" \
      --cue-gate "${ROOT}/gates/cue_gate.json" --limit "${F2_LIMIT:-10}" --expect "${MODELS}" --jobs "${MAIN_JOBS}" \
      --main-wall-h "$(python -c "print(${F2_MAIN_MIN:?}/60)")" --gate "${ROOT}/gates/smoke_gate.json"
    ;;
  analyse)
    if [[ -e "${ROOT}/analysis/metrics.json" ]]; then mv "${ROOT}/analysis" "${ROOT}/analysis_before_${SLURM_JOB_ID}"; fi
    python -m wf.research.f2.analysis --items "${ITEMS}" --items-sha "${SHA}" --cue-gate "${ROOT}/gates/cue_gate.json" \
      --smoke-gate "${ROOT}/gates/smoke_gate.json" --out-root "${ROOT}" --out-dir "${ROOT}/analysis" --expect-models "${MODELS}"
    ;;
  *) echo "unknown F2_MODE ${F2_MODE}" >&2; exit 2 ;;
esac
echo "=== F2 ${F2_MODE} END $(date) ==="
