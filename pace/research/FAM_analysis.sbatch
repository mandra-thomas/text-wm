#!/bin/bash
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#
# FAM's analysis and report (notes/research/FAM_design.md, section 11). Refuses (exit 3, nothing computed) while a
# further training job could still follow; it then submits itself once, with FINAL=1, for the evening of 16 December,
# when no job can start any more. FINAL=1 analyses whatever exists.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/FAM
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd $R/code || exit 2
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
[[ -f $R/analysis/SHA256SUMS ]] && { echo "report already written (to re-analyse after a resubmission, move analysis/ aside first)"; exit 0; }
refuse() { echo "ANALYSIS REFUSED: $1 (job ${SLURM_JOB_ID:-}, $(date)); fix the checkout and resubmit this job" | tee -a $R/logs/ANALYSIS_REFUSED.txt; exit 2; }
test -z "$(git status --porcelain)" || refuse "dirty checkout"
git describe --tags --exact-match --match 'research-FAM-design-frozen-*' HEAD || refuse "not at a FAM freeze tag"
echo "analysis commit $(git rev-parse HEAD) $(date) FINAL=${FINAL:-}"
"$PY" scripts/research/FAM_analysis.py analyse $R $R/probes/probes.jsonl $R/analysis ${FINAL:+--final}
rc=$?
if [[ $rc -eq 3 && -z "${FINAL:-}" && ! -f $R/JOB_FINAL ]]; then
  FINAL=1 sbatch --parsable --export=ALL -A coc -q coc-ice --nice=300 -J FAM-final -o $R/logs/final_%j.out \
    --begin=2026-12-16T19:30:00 pace/research/FAM_analysis.sbatch | tee $R/JOB_FINAL
fi
exit $rc
