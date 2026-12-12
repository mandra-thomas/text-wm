#!/bin/bash
#SBATCH --job-name=XA-an
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/XA/logs/%x-%j.out
# XA: exploratory integrated analysis of archived scores (notes/research/XA_plan.md). CPU only; reads other studies'
# folders read-only and writes only under research/XA/out.
set -uo pipefail
XA=/storage/ice1/2/1/gmat3/research/XA
R=/storage/ice1/2/1/gmat3/research
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$XA/code" || exit 2
echo "=== XA job ${SLURM_JOB_ID:-none} host $(hostname) start $(date) commit $(git rev-parse HEAD)"
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty checkout: no work done"; exit 3; }
echo "B_metrics $(sha256sum $XA/inputs/B_metrics.json)"
"$PY" scripts/research/XA_test.py > "$XA/out/test.log" 2>&1 || { echo "planted tests failed: no analysis"; tail -20 "$XA/out/test.log"; exit 4; }
tail -1 "$XA/out/test.log"
"$PY" -W ignore scripts/research/XA_analysis.py --out "$XA/out/analysis" --b2 $R/B2 --b7 $R/B7Bt --fam $R/FAM \
  --dr $R/DR --b $R/B --b-metrics "$XA/inputs/B_metrics.json"
rc=$?; echo "=== END rc=$rc $(date)"; exit $rc
