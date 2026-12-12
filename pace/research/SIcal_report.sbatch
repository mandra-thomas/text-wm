#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#
# SIcal report (CPU): runs after both GPU workers have ended in any state. Writes analysis/SIcal_metrics.json,
# SIcal_report.md and SHA256SUMS. A missing or unusable run is listed in the report, never imputed.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SIcal}
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE
cd "$CODE"
# shellcheck disable=SC1091
source pace/research/SIcal_guard.sh
TAG=$(sical_guard full) || { echo "$TAG"; exit 1; }
echo "=== SIcal report $(date) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-none} ==="
for w in A B; do echo "smoke gate $w:"; cat "$R/gates/smoke_$w.json" 2>/dev/null | head -c 600 || echo "(none)"; echo; done
if "$PY" scripts/research/SIcal_build_probes.py --check-dir "$R/probes" --expected pace/research/probes_sical.expected.json; then
  echo "pass: probe files match the frozen expectation" > "$R/probes/probe_check.txt"
else
  echo "FAIL: probe files differ from the frozen expectation" > "$R/probes/probe_check.txt"; echo "WARNING: probe check failed"
fi
"$PY" scripts/research/SIcal_analysis.py report "$R/runs" "$R/probes" "$R/analysis"
ls -la "$R/analysis"
