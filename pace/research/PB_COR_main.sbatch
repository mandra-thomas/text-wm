#!/bin/bash
# PB-COR main run (26 seeds x 2 worlds x 13 arms = 676 arm units; measured pace about 4.2 h on 24 workers, x1.3); resubmit the same file to resume.
# Submit from the execution checkout of the frozen commit:  cd $ROOT/exec/<name> && sbatch pace/research/PB_COR_main.sbatch
# The lead weighting is read from the calibration gate file ($ROOT/calib2/calibration_summary/calibration.json, key
# "lead", written by the fixed lead rule from competence data only); the job refuses to start without it. CPU only; no --deadline.
#SBATCH -J PB-COR-main
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=6:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_COR/logs/PB-COR-main_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
RUN=$ROOT/main
CODE=$(pwd)
T0=$(date +%s)
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date)"
[ -z "$(git status --porcelain)" ] || { echo "checkout not clean"; exit 1; }
[ -f wf/research/pbcor/run.py ] || { echo "not a PB-COR checkout"; exit 1; }
CALIB=$ROOT/calib2/calibration_summary/calibration.json
[ -f "$CALIB" ] || { echo "calibration gate file $CALIB missing: refusing to start"; exit 1; }
LEAD=$($PY -c "import json,sys; v=json.load(open(sys.argv[1])).get('lead'); print(v if v in ('IPW','IPWC') else '')" "$CALIB")
[ -n "$LEAD" ] || { echo "no valid lead in $CALIB: refusing to start"; exit 1; }
echo "lead $LEAD from $CALIB (sha256 $(sha256sum "$CALIB" | cut -c1-16))"
CACHE=${TMPDIR:-/tmp}/pbcor_main_$SLURM_JOB_ID          # node-local; prep units are redone when it is gone
UNTIL=$(( T0 + 21600 - 900 ))                                  # no new unit in the last 15 minutes
$PY wf/research/pbcor/run.py --root "$RUN" --plan pace/research/PB_COR_runlist_main.json --workers 24 \
    --until $UNTIL --cache "$CACHE" --max-mb 900
rc=$?; echo "runner rc=$rc $(( $(date +%s) - T0 ))s"
rm -rf "$CACHE"
[ $rc -eq 0 ] && { $PY scripts/research/PB_COR_analysis.py --root "$RUN" --refs "$ROOT/design2" --lead "$LEAD" --out "$RUN/analysis" > "$RUN/analysis.log" 2>&1; echo "analysis rc=$?"; }
echo "end $(date)"; exit $rc
