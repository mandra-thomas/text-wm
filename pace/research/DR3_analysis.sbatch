#!/bin/bash
#SBATCH --job-name=DR3-analysis
#SBATCH --no-requeue
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 1:00:00
# DR3 analysis (CPU): metrics, automatic report, SHA256SUMS. It refuses (exit 3, nothing computed) while training may
# continue; it then queues itself once, with FINAL=1, for 16 December 10:30.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep -q '^research-DR3-design-frozen-' || { echo "not at a DR3 freeze tag"; exit 3; }
[[ -f "$R/analysis/SHA256SUMS" ]] && { echo "a report exists; move analysis/ aside to re-analyse"; exit 0; }
FIN=(); [[ "${FINAL:-0}" == 1 ]] && FIN=(--final)
rc=0
"$PY" scripts/research/DR3_analysis.py analyse "$R" "$R/probes/probes.jsonl" "$R/probes/DR3_refs.json" "$R/analysis" \
    --calib-gate "$R/gate_calib.json" --platform-gate "$R/runs/gate_platform.json" --commit-file "$R/COMMIT" \
    --check-provenance "${FIN[@]}" || rc=$?
if [[ $rc == 3 && "${FINAL:-0}" != 1 ]]; then
  FINAL=1 sbatch --export=ALL -A coc -q coc-ice --nice=300 --begin=2026-12-16T10:30:00 -J DR3-final \
      -o "$R/logs/final_%j.out" pace/research/DR3_analysis.sbatch && echo "queued the final analysis for 16 Dec 10:30"
  exit 0
fi
exit $rc
