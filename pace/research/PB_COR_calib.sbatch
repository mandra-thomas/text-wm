#!/bin/bash
# PB-COR calibration (competence only, neutral line, 3 seeds x 2 worlds x 13 arms = 78 arm units; measured pace about 2300 s, x1.3).
# Submit from the execution checkout of the frozen commit:  cd $ROOT/exec/<name> && sbatch pace/research/PB_COR_calib.sbatch
# Its calibration_summary/calibration.json carries the lead weighting that PB_COR_main.sbatch reads. CPU only; no --deadline.
#SBATCH -J PB-COR-calib
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=1:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_COR/logs/PB-COR-calib_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
RUN=$ROOT/calib2
CODE=$(pwd)
T0=$(date +%s)
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date)"
[ -z "$(git status --porcelain)" ] || { echo "checkout not clean"; exit 1; }
[ -f wf/research/pbcor/run.py ] || { echo "not a PB-COR checkout"; exit 1; }
CACHE=${TMPDIR:-/tmp}/pbcor_calib_$SLURM_JOB_ID          # node-local; prep units are redone when it is gone
UNTIL=$(( T0 + 3600 - 900 ))                                  # no new unit in the last 15 minutes
$PY wf/research/pbcor/run.py --root "$RUN" --plan pace/research/PB_COR_runlist_calib.json --workers 24 \
    --until $UNTIL --cache "$CACHE" --max-mb 900
rc=$?; echo "runner rc=$rc $(( $(date +%s) - T0 ))s"
rm -rf "$CACHE"
[ $rc -eq 0 ] && { $PY scripts/research/PB_COR_analysis.py --calib --root "$RUN" --out "$RUN/calibration_summary" > "$RUN/analysis.log" 2>&1; echo "calibration summary rc=$?"; }
echo "end $(date)"; exit $rc
