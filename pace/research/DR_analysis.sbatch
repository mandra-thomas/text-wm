#!/bin/bash
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#
# DR's OLMo analysis and report (with the W6 platform's metrics beside it if they exist). Refuses (exit 3, nothing
# computed) while OLMo training may still continue (design section 9); it then submits itself once, with FINAL=1, for
# the evening of 16 December, when no job can start any more. FINAL=1 analyses whatever exists.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/DR
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd $R/code || exit 2
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
[[ -f $R/analysis/SHA256SUMS ]] && { echo "report already written"; exit 0; }
"$PY" scripts/research/DR_analysis.py analyse $R/runs $R/probes/probes.jsonl $R/refs/DR_refs.json $R/analysis \
    --platform olmo --gate $R/gate_competence.json --other-metrics $R/w6/analysis/DR_metrics.json ${FINAL:+--final}
rc=$?
if [[ $rc -eq 3 && -z "${FINAL:-}" && ! -f $R/JOB_FINAL ]]; then
  FINAL=1 sbatch --parsable --export=ALL -A coc -q coc-ice --nice=300 -J DR-final -o $R/logs/final_%j.out \
      --begin=2026-12-16T19:30:00 pace/research/DR_analysis.sbatch | tee $R/JOB_FINAL
fi
exit $rc
