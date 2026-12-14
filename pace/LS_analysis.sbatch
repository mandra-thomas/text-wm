#!/bin/bash
#SBATCH --job-name=LS-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=logs/LS_analysis_%j.out
#SBATCH --error=logs/LS_analysis_%j.err
#
# LS analysis (CPU), after every model job has ended (afterany): python -m wf.research.ls.analysis, run once from the
# frozen checkout. Models whose gate failed or whose job did not finish are reported as such, never silently dropped.
set -euo pipefail
ROOT="${LS_ROOT:?}"; CODE="${LS_CODE:?}"
cd "${CODE}"
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-legit-semantic-(frozen|deviation)-' \
  || { echo "not at an LS tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2 PYTHONPATH="${CODE}"
activate_serve
python -m wf.research.ls.frozen --check "${ROOT}/items"
if [[ -n "${LS_THINK_EXTRA:-}" ]]; then  # LS-D1: descriptive report of the reasoning extra (not a frozen reading)
  python - "${ROOT}" <<'PY'
import json, sys
from pathlib import Path
from wf.research.ls.score import read_jsonl, write_atomic
from wf.research.ls.think import analyse
root = Path(sys.argv[1]); m = "qwen3.8-27b"
out = root / "analysis_think_extra"; out.mkdir(exist_ok=True)
td, ed = root / "think" / m, root / "evaluation" / m
if not (td / "DONE.json").exists() or not (ed / "DONE.json").exists():
    write_atomic(out / "think.json", {"status": "incomplete (reasoning or evaluation not done)"})
else:
    write_atomic(out / "think.json", {"status": "descriptive extra (deviation LS-D1)",
                                      **analyse(read_jsonl(td / "scores.jsonl"), read_jsonl(ed / "scores.jsonl"))})
print((out / "think.json").read_text())
PY
  exit 0
fi
if [[ -n "${LS_SMOKE_READOUT:-}" ]]; then
  python -m wf.research.ls.smoke --root "${ROOT}" --cost
  exit 0
fi
PLAN="${LS_PLAN:?}"
[[ ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] || { echo "analysis of plan ${PLAN} already run once: refused"; exit 2; }
# First analysis of a plan: if a model is unfinished it writes PENDING.json only (no estimand). After the one
# resubmission (LS_FINAL=1, set by pace/LS_submit.sh resubmit) it runs once and reports what is unfinished.
FINAL=()
[[ -n "${LS_FINAL:-}" ]] && FINAL=(--force-final)
python -m wf.research.ls.analysis --root "${ROOT}" --plan "${PLAN}" ${FINAL[@]+"${FINAL[@]}"}
