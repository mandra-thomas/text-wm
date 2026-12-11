#!/bin/bash
# Analysis of Workstream B's 7B expansion (jobs 7687623, seed 0, and 7688327, seed 1), with B's frozen scripts, unchanged.
#   bash pace/research/B_post7b.sh B_FOLDER     (run from a clean checkout containing this file)
# B_FOLDER holds runs/ and probes/probes.jsonl: /storage/ice1/2/1/gmat3/research/B on ICE (PY=/storage/ice1/2/1/gmat3/envs/train/bin/python)
# or the archived copy on the laptop (PY=<absolute path>/text-wm-pilot/.venv/bin/python). CPU, about a minute. Writes
# B_FOLDER/analysis_7b/ and never touches B_FOLDER/analysis/.
# Reading: descriptive only. Two seeds, LR9 only, so no primary test, no "difference" or "no difference".
set -euo pipefail
B=$(cd "$1" && pwd); PY=${PY:-python3}
cd "$(dirname "$0")/../.."
# B_analysis.py, B_gate.py and the house modules as frozen (fd66029); B_postprocess.py as committed before any 1B result (87726df)
git diff --quiet fd66029 -- scripts/research/B_analysis.py scripts/research/B_gate.py wf/research/house || { echo "differs from the frozen commit, or commit absent from this clone"; exit 3; }
git diff --quiet 87726df -- scripts/research/B_postprocess.py || { echo "B_postprocess.py differs from 87726df"; exit 3; }
missing=0
for s in 0 1; do for a in S P PR T Q M50; do
  [[ -f "$B/runs/OLMo-2-1124-7B/LR9/$a/seed$s/DONE" ]] || { echo "MISSING 7B run: $a seed$s"; missing=$((missing+1)); }
done; done
echo "missing 7B runs: $missing of 12 (the tables print 'missing' for them)"
mkdir -p "$B/analysis_7b/root"
for m in OLMo-2-0425-1B OLMo-2-1124-7B; do ln -sfn "$B/runs/$m" "$B/analysis_7b/root/$m"; done
"$PY" scripts/research/B_analysis.py "$B/analysis_7b/root" "$B/probes/probes.jsonl" "$B/analysis_7b/B_7b_metrics.json"
"$PY" scripts/research/B_postprocess.py "$B/analysis_7b/B_7b_metrics.json" "$B/analysis_7b/root" "$B/probes/probes.jsonl" "$B/analysis_7b/B_7b_postprocess.json" --base OLMo-2-1124-7B
# the frozen post-processing also writes the primary-family block; with two seeds and one world it must not be read
"$PY" - "$B/analysis_7b/B_7b_postprocess.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["primary"] = "removed: two seeds, LR9 only, descriptive expansion (D-B1); no reading is allowed"
json.dump(d, open(sys.argv[1], "w"), indent=1, sort_keys=True)
PYEOF
"$PY" scripts/research/B_report_7b.py "$B/analysis_7b/B_7b_metrics.json" "$B/analysis_7b/B_7b_postprocess.json" > "$B/analysis_7b/B_7b_tables.md"
(cd "$B/analysis_7b" && { sha256sum B_7b_* 2>/dev/null || shasum -a 256 B_7b_*; } > SHA256SUMS)
echo "written $B/analysis_7b"
