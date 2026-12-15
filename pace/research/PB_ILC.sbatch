#!/bin/bash
#SBATCH --job-name=PB-ILC-main
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --nice=2000
#SBATCH --deadline=2026-12-16T21:00:00
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PB_ILC/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PB_ILC/logs/%x_%j.err
# PB-ILC: smoke of every run type, then all runs (resumable), then the analysis. CPU only.
# PB_ILC_CODE: immutable checkout of the frozen tag.
set -u
ROOT=/storage/ice1/2/1/gmat3/research/PB_ILC
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "${PB_ILC_CODE:?}" || exit 1
echo "code $(cat COMMIT) start $(date)"
S=$(mktemp -d)
$PY scripts/research/PB_ILC/run.py --out "$S" --workers 24 --minutes 20 --smoke || { echo "SMOKE FAILED"; exit 1; }
rm -rf "$S"
$PY scripts/research/PB_ILC/run.py --out "$ROOT/main" --workers 24 --minutes 210 --max-mb 150
RC=$?
$PY scripts/research/PB_ILC/analyse.py --out "$ROOT/main" --pred notes/research/PB_ILC_analysis/predictions.json --dest "$ROOT/analysis" \
  || { echo "ANALYSIS FAILED"; exit 1; }
du -sm "$ROOT"
echo "end $(date) runs exit $RC"
exit $RC
