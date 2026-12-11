#!/bin/bash
#SBATCH --job-name=FM-cpu
#SBATCH --no-requeue
#SBATCH --nice=900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#
# FM analysis (notes/research/FM_design.md sections 6 to 11). Submit with -A coc -p ice-cpu -t 1:00:00.
#   FM_STAGE=1  needs every stage-1 cell complete for every model (otherwise: writes analysis/STOPPED_incomplete.md,
#               exits 1, and the chain stops for the coordinator; no automatic retry). Writes analysis/metrics_stage1.json,
#               analysis/expand.json (the pre-specified expansion rule), analysis/report_stage1.md and SHA256SUMS. If
#               the rule does not pass, it cancels the expansion jobs named in analysis/chain.json and copies the
#               stage-1 report to analysis/report.md.
#   FM_STAGE=2  writes analysis/metrics_stage2.json (with the attribution rule), analysis/report.md and SHA256SUMS.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
# shellcheck disable=SC1091
source "${FM_ROOT}/code/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
activate_serve
ITEMS="${FM_ROOT}/items/items_fm.jsonl"
SHA=$(cat "${FM_ROOT}/items/items_fm.sha256")
STAGE="${FM_STAGE:?}"
AN="${FM_ROOT}/analysis"
mkdir -p "${AN}"
echo "=== FM analysis stage ${STAGE} START $(date) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) ==="
X2RUNS=/storage/ice1/2/1/gmat3/research/X2/textworld/runs/chat
python - "${ITEMS}" "${SHA}" "${FM_ROOT}/runs" "${STAGE}" <<'PY' || { echo "scores incomplete: chain stopped"; exit 1; }
import json, math, sys
from pathlib import Path
from wf.research import x1
from wf.research.fm import design as D
from wf.research.fm.score import scored
items = scored(x1.load_items(sys.argv[1], sys.argv[2]))
stage = int(sys.argv[4])
missing = {}
for m in D.MODELS:
    p = Path(sys.argv[3]) / m / "scores.jsonl"
    have = {(r["cell"], r["id"], r["line"]) for r in (x1._read_jsonl(p) if p.exists() else []) if math.isfinite(r["L"])}
    want = {(c["cell"], t["id"], ln) for c in D.cells_for(m) if c["stage"] <= stage for t in items for ln in D.LINES}
    if want - have:
        missing[m] = len(want - have)
if missing:
    Path(sys.argv[3]).parent.joinpath("analysis", "STOPPED_incomplete.md").write_text(
        f"# FM stopped at stage {stage}: incomplete scores\n\nUnits missing or not finite per model: {missing}. "
        "No automatic retry (design section 10). The coordinator may resubmit the failed GPU job once, for an "
        "infrastructure failure only, within the ledger reservation; scoring resumes from the saved units.\n")
    print("missing", missing); sys.exit(1)
PY
if [[ "${STAGE}" == "1" ]]; then
  python -m wf.research.fm.analysis --stage 1 --items "${ITEMS}" --items-sha "${SHA}" --runs "${FM_ROOT}/runs" \
    --x2-runs "${X2RUNS}" --out "${AN}/metrics_stage1.json" --expand-out "${AN}/expand.json"
  python -m wf.research.fm.report --metrics "${AN}/metrics_stage1.json" --out "${AN}/report_stage1.md" \
    --gate "${FM_ROOT}/gates/gate.json" --expand "${AN}/expand.json"
  EXPAND=$(python -c "import json;print(json.load(open('${AN}/expand.json'))['expand'])")
  echo "expansion rule: expand=${EXPAND}"
  if [[ "${EXPAND}" != "True" ]]; then
    cp "${AN}/report_stage1.md" "${AN}/report.md"
    for j in $(python -c "import json;c=json.load(open('${AN}/chain.json'));print(c.get('expand',''),c.get('analyse2',''))"); do
      [[ -n "${j}" ]] && scancel "${j}" && echo "cancelled ${j} (expansion rule did not pass); its ledger reservation is to be released"
    done
  fi
else
  python -m wf.research.fm.analysis --stage 2 --items "${ITEMS}" --items-sha "${SHA}" --runs "${FM_ROOT}/runs" \
    --x2-runs "${X2RUNS}" --out "${AN}/metrics_stage2.json" --stage1-metrics "${AN}/metrics_stage1.json"
  python -m wf.research.fm.report --metrics "${AN}/metrics_stage2.json" --out "${AN}/report.md" \
    --gate "${FM_ROOT}/gates/gate.json" --stage1-metrics "${AN}/metrics_stage1.json" --expand "${AN}/expand.json"
fi
(cd "${AN}" && sha256sum ./*.json ./*.md > SHA256SUMS)
echo "=== FM analysis stage ${STAGE} END $(date) ==="
