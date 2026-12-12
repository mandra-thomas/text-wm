#!/bin/bash
#SBATCH --job-name=B7Bt-analysis
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/B7Bt/logs/analysis_%j.out
# B7Bt analysis (design section 8): B2's frozen analysis on the 7B runs, plus B7Bt's additions. Refuses (exit 3, nothing
# computed) while training could still continue, then queues itself once with FINAL=1 for 16 December 19:30. With a
# failed or absent calibration gate it writes nothing.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/B7Bt
cd $R/code_b || exit 2
git describe --exact-match --match "research-B7Bt-main-frozen-*" >/dev/null || { echo "checkout is not at the stage-B tag"; exit 3; }
[[ -f $R/analysis/SHA256SUMS ]] && { echo "report already written"; exit 0; }
PYTHONPATH=$R/code_b PYTHONDONTWRITEBYTECODE=1 /storage/ice1/2/1/gmat3/envs/train/bin/python scripts/research/B7Bt_analysis.py \
  $R/runs /storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl $R/analysis --gate $R/calib/gate.json \
  --b2-root /storage/ice1/2/1/gmat3/research/B2/runs ${FINAL:+--final}
rc=$?
if [[ $rc -eq 3 && -z "${FINAL:-}" && ! -f $R/JOB_FINAL ]]; then
  FINAL=1 sbatch --parsable --export=ALL -A coc -q coc-ice -J B7Bt-final --begin=2026-12-16T19:30:00 pace/research/B7Bt_analysis.sbatch | tee $R/JOB_FINAL
fi
exit $rc
