#!/bin/bash
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#
# DR2 analysis and report. Refuses (exit 3) while training may continue; then queues itself once for 16 December 19:30.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/DR2
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd $R/code || exit 2
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
test -z "$(git status --porcelain)" || { echo "dirty checkout: no analysis"; exit 2; }
git tag --points-at HEAD | grep -q '^research-DR2-design-frozen-' || { echo "not at a DR2 freeze tag: no analysis"; exit 2; }
[[ -f $R/analysis/SHA256SUMS ]] && { echo "report already written"; exit 0; }
"$PY" scripts/research/DR2_analysis.py analyse $R/runs $R/probes/probes.jsonl $R/probes/DR2_refs.json $R/analysis \
    --gate $R/gate_competence.json --calib-gate $R/gate_calib.json --commit-file $R/COMMIT --check-provenance \
    --other-metrics /storage/ice1/2/1/gmat3/research/DR/w6/analysis/DR_metrics.json ${FINAL:+--final}
rc=$?
if [[ $rc -eq 3 && -z "${FINAL:-}" && ! -f $R/JOB_FINAL ]]; then
  J=$(FINAL=1 sbatch --parsable --export=ALL -A coc -q coc-ice --nice=300 -J DR2-final -o $R/logs/final_%j.out \
      --begin=2026-12-16T19:45:00 pace/research/DR2_analysis.sbatch) && echo "$J" > $R/JOB_FINAL
fi
exit $rc
