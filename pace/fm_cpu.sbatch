#!/bin/bash
#SBATCH --job-name=FM-cpu
#SBATCH --no-requeue
#SBATCH --nice=900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#
# FM gate and analyses (notes/research/FM_design.md sections 6 to 11); -A coc -q coc-ice -p ice-cpu. Each runs after its GPU
# job whether that succeeded or not (afterany), so that a failure is written down, and submits the next stage itself,
# retrying for up to 6 hours while the cap on submitted jobs is full (fm_lib.sh).
#   FM_STAGE=gate  the smoke gate, gates/gate.json. Pass: submits main and analyse1. Fail: analysis/STOPPED_gate.md, exit 1.
#   FM_STAGE=1     if a screening unit of Qwen or OLMo is missing (complete.py): analysis/STOPPED_incomplete.md (counts only,
#                  no effect), exit 1. Otherwise analysis/metrics_stage1.json, expand.json (the pre-specified expansion
#                  rule), report_stage1.md, report.md (a copy, replaced by stage 2) and SHA256SUMS; then, if the rule
#                  passes, submits expand and analyse2.
#   FM_STAGE=2     the same completeness check for the expansion's cells, analysis/metrics_stage2.json (with the attribution
#                  rule), report.md and SHA256SUMS.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
export FM_ROOT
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
# whatever the reason, a job that ends in an error leaves a note
trap 'rc=$?; if [[ ${rc} -ne 0 ]]; then printf "# FM %s job %s ended with error code %s at %s\n\nSee logs/ for this job, and any STOPPED or SUBMIT_FAILED note here.\n" "${STAGE}" "${SLURM_JOB_ID:-}" "${rc}" "$(date)" > "${AN}/ERROR_${STAGE}.md"; fi' EXIT
echo "=== FM analysis stage ${STAGE} START $(date) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) tag=$(git describe --tags --exact-match HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
# shellcheck disable=SC1091
source pace/fm_lib.sh
if [[ "${STAGE}" == "gate" ]]; then
  git describe --tags --match 'research-FM-design-frozen-*' --exact-match HEAD || { echo "HEAD is not an FM freeze tag: refused"; exit 2; }
  mkdir -p "${FM_ROOT}/gates"
  rm -f "${FM_ROOT}/gates/gate.new.json"
  if ! python -m wf.research.fm.gate --smoke "${FM_ROOT}/smoke" --items "${ITEMS}" --items-sha "${SHA}" \
      --limit "$(python -c 'from wf.research.fm.design import SMOKE_PAIRS; print(SMOKE_PAIRS)')" --commit "$(git rev-parse HEAD)" \
      --x2-runs "${X2RUNS}" --out "${FM_ROOT}/gates/gate.new.json"; then
    [[ ! -e "${FM_ROOT}/gates/gate.new.json" ]] || mv "${FM_ROOT}/gates/gate.new.json" "${FM_ROOT}/gates/gate.json"
    { echo "# FM stopped: the smoke gate did not pass"; echo; echo "Nothing after the smoke was submitted. A failed gate is never bypassed or retried automatically."; echo
      echo '```'; cat "${FM_ROOT}/gates/gate.json" 2>/dev/null || echo "no gate.json: the gate itself crashed; see the job log"; echo '```'; } > "${AN}/STOPPED_gate.md"
    exit 1
  fi
  mv "${FM_ROOT}/gates/gate.new.json" "${FM_ROOT}/gates/gate.json"
  MA=$(fm_submit_job main pace/fm_gpu.sbatch 1 "$(fm_job main models)" "$(fm_job main time)" ice-gpu "") || exit 1
  A1=$(fm_submit_job analyse1 pace/fm_cpu.sbatch 1 none 7:30:00 ice-cpu "afterany:${MA}") || exit 1
  echo "gate passed; submitted main ${MA}, analyse1 ${A1}"
  exit 0
fi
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
else
  python -m wf.research.fm.analysis --stage 2 --items "${ITEMS}" --items-sha "${SHA}" --runs "${FM_ROOT}/runs" \
    --x2-runs "${X2RUNS}" --out "${AN}/metrics_stage2.json" --stage1-metrics "${AN}/metrics_stage1.json"
  python -m wf.research.fm.report --metrics "${AN}/metrics_stage2.json" --out "${AN}/report.md" \
    --gate "${FM_ROOT}/gates/gate.json" --stage1-metrics "${AN}/metrics_stage1.json" --expand "${AN}/expand.json"
fi
(cd "${AN}" && sha256sum ./*.json ./*.md > SHA256SUMS)
if [[ "${STAGE}" == "1" && "${EXPAND}" == "True" ]]; then
  EX=$(fm_submit_job expand pace/fm_gpu.sbatch 2 "$(fm_job expand models)" "$(fm_job expand time)" ice-gpu "") || exit 1
  A2=$(fm_submit_job analyse2 pace/fm_cpu.sbatch 2 none 1:00:00 ice-cpu "afterany:${EX}") || exit 1
  echo "expansion rule passed; submitted expand ${EX}, analyse2 ${A2}"
fi
echo "=== FM analysis stage ${STAGE} END $(date) ==="
