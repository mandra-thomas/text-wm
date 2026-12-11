#!/bin/bash
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#
# B2's analysis and report. Refuses (exit 3, nothing computed) while training may still continue, so that no contrast is
# seen before a possible resubmission (design section 10); it then submits itself once, with --final, for the evening of 16
# December, when no job can start any more. FINAL=1 analyses whatever exists.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/B2
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd $R/code || exit 2
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
[[ -f $R/analysis/SHA256SUMS ]] && { echo "report already written"; exit 0; }
"$PY" scripts/research/B2_analysis.py analyse $R/runs $R/probes/probes.jsonl $R/analysis --gate-file $R/gate_expand.json ${FINAL:+--final}
rc=$?
if [[ $rc -eq 3 && -z "${FINAL:-}" && ! -f $R/JOB_FINAL ]]; then
  FINAL=1 sbatch --parsable --export=ALL -A coc -q coc-ice -J B2-final -o $R/logs/final_%j.out --begin=2026-12-16T19:30:00 pace/research/B2_analysis.sbatch | tee $R/JOB_FINAL
fi
exit $rc
