#!/bin/bash
#SBATCH --job-name=FM-cpu
#SBATCH --no-requeue
#SBATCH --nice=900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#
# FM analysis (notes/research/FM_design.md sections 6 to 11); -A coc -q coc-ice -p ice-cpu. Runs after the GPU jobs whether
# they succeeded or not (afterany), so that a failure is written down.
#   FM_STAGE=1  if a screening unit of Qwen or OLMo is missing (complete.py): writes analysis/STOPPED_incomplete.md (counts only, no effect), exits 1;
#               the expansion job, which needs this job's success, is then cancelled by Slurm. Otherwise writes
#               analysis/metrics_stage1.json, expand.json (the pre-specified expansion rule), report_stage1.md,
#               report.md (a copy, replaced by stage 2) and SHA256SUMS, and cancels the expansion job if the rule says no.
#   FM_STAGE=2  does nothing unless analysis/expand.json says expand true; then the same completeness check for the
#               expansion's cells, analysis/metrics_stage2.json (with the attribution rule), report.md and SHA256SUMS.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
# shellcheck disable=SC1091
source "${FM_ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
activate_serve
ITEMS="${FM_ROOT}/items/items_fm.jsonl"
SHA=$(python -c "import json;print(json.load(open('wf/research/fm/frozen.json'))['items_sha256'])")
STAGE="${FM_STAGE:?}"
AN="${FM_ROOT}/analysis"
X2RUNS=/storage/ice1/2/1/gmat3/research/X2/textworld/runs/chat
mkdir -p "${AN}"
echo "=== FM analysis stage ${STAGE} START $(date) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) tag=$(git describe --tags --exact-match HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
MODE=full
if [[ "${STAGE}" == "2" ]]; then
  MODE=$(python -c "
import json
try:
    e = json.load(open('${AN}/expand.json')); print(e['mode'] if e.get('expand') is True else 'none')
except Exception:
    print('none')")
  [[ "${MODE}" != "none" ]] || { echo "no expansion (analysis/expand.json): the stage-1 report stands"; exit 0; }
fi
python -m wf.research.fm.complete --items "${ITEMS}" --items-sha "${SHA}" --root "${FM_ROOT}" --stage "${STAGE}" --mode "${MODE}" \
  || { echo "scores incomplete: chain stopped"; exit 1; }
if [[ "${STAGE}" == "1" ]]; then
  python -m wf.research.fm.analysis --stage 1 --items "${ITEMS}" --items-sha "${SHA}" --runs "${FM_ROOT}/runs" \
    --x2-runs "${X2RUNS}" --out "${AN}/metrics_stage1.json" --expand-out "${AN}/expand.json"
  python -m wf.research.fm.report --metrics "${AN}/metrics_stage1.json" --out "${AN}/report_stage1.md" \
    --gate "${FM_ROOT}/gates/gate.json" --expand "${AN}/expand.json"
  cp "${AN}/report_stage1.md" "${AN}/report.md"
  EXPAND=$(python -c "import json;print(json.load(open('${AN}/expand.json'))['expand'])")
  echo "expansion rule: expand=${EXPAND}"
  if [[ "${EXPAND}" != "True" && -f "${AN}/chain.txt" ]]; then
    EX=$(awk '$1 == "expand" {print $2}' "${AN}/chain.txt" | tail -1)
    if [[ -n "${EX}" ]]; then
      scancel "${EX}" && echo "cancelled ${EX}: the expansion rule did not pass; its ledger reservation is to be released"
    fi
  fi
else
  python -m wf.research.fm.analysis --stage 2 --items "${ITEMS}" --items-sha "${SHA}" --runs "${FM_ROOT}/runs" \
    --x2-runs "${X2RUNS}" --out "${AN}/metrics_stage2.json" --stage1-metrics "${AN}/metrics_stage1.json"
  python -m wf.research.fm.report --metrics "${AN}/metrics_stage2.json" --out "${AN}/report.md" \
    --gate "${FM_ROOT}/gates/gate.json" --stage1-metrics "${AN}/metrics_stage1.json" --expand "${AN}/expand.json"
fi
(cd "${AN}" && sha256sum ./*.json ./*.md > SHA256SUMS)
echo "=== FM analysis stage ${STAGE} END $(date) ==="
