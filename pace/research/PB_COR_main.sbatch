#!/bin/bash
# PB-COR main run (26 seeds x 2 worlds x 13 arms = 676 arm units; measured pace about 4.2 h on 24 workers; limit 9 h); resubmit the same file to resume.
# A job that ends incomplete keeps the node-local prepared data of unfinished (world, seed)s, hashed, in $ROOT/main_prep_carry;
# a resubmission verifies and restores them before the runner, so nothing is refitted (design note, section 10).
# Submit from the execution checkout of the frozen commit:  cd $ROOT/exec/<name> && sbatch pace/research/PB_COR_main.sbatch
# The lead weighting is read from the calibration gate file ($ROOT/calib2/calibration_summary/calibration.json, key "lead",
# written by the fixed lead rule from competence data only) by scripts/research/PB_COR_gate.py, which refuses a file of
# another commit than HEAD, of another calibration plan, or incomplete; the analysis re-reads and re-checks it. CPU only; no --deadline.
# Overrides (set before sbatch): PBCOR_RUN, PBCOR_PLAN, PBCOR_LIMIT_S (must match --time), PBCOR_CALIB_PLAN.
#SBATCH -J PB-COR-main
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=9:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_COR/logs/PB-COR-main_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
RUN=${PBCOR_RUN:-$ROOT/main}
PLAN=${PBCOR_PLAN:-pace/research/PB_COR_runlist_main.json}
LIMIT_S=${PBCOR_LIMIT_S:-32400}
CALIB_PLAN=${PBCOR_CALIB_PLAN:-pace/research/PB_COR_runlist_calib.json}
T0=$(date +%s)
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date) run $RUN plan $PLAN limit ${LIMIT_S}s"
[ -z "$(git status --porcelain)" ] || { echo "checkout not clean"; exit 1; }
[ -f wf/research/pbcor/run.py ] || { echo "not a PB-COR checkout"; exit 1; }
CALIB=$ROOT/calib2/calibration_summary/calibration.json
[ -f "$CALIB" ] || { echo "calibration gate file $CALIB missing: refusing to start"; exit 1; }
LEAD=$($PY scripts/research/PB_COR_gate.py --calib-file "$CALIB" --plan "$CALIB_PLAN") || { echo "gate refused $CALIB: refusing to start"; exit 1; }
echo "lead $LEAD from $CALIB (sha256 $(sha256sum "$CALIB" | cut -c1-16))"
CACHE=${TMPDIR:-/tmp}/pbcor_main_$SLURM_JOB_ID          # node-local; prep units are redone when it is gone
CARRY=$ROOT/main_prep_carry                                   # prepared data kept by an incomplete job, never refitted
mkdir -p "$CACHE"
if [ -f "$CARRY/SHA256SUMS" ]; then
    if (cd "$CARRY" && sha256sum -c --quiet SHA256SUMS); then cp -a "$CARRY"/. "$CACHE"/ && rm -f "$CACHE/SHA256SUMS"
        echo "restored carried prepared data (manifest sha256 $(sha256sum "$CARRY/SHA256SUMS" | cut -c1-16))"
    else echo "carried prepared data fail their hashes: not restored (affected units are not assessable)"; fi
fi
UNTIL=$(( T0 + LIMIT_S - 900 ))                               # no new unit in the last 15 minutes
$PY -m wf.research.pbcor.run --root "$RUN" --plan "$PLAN" --workers 24 \
    --until $UNTIL --cache "$CACHE" --max-mb 900
rc=$?; echo "runner rc=$rc $(( $(date +%s) - T0 ))s"
if [ $rc -ne 0 ] && [ -n "$(ls -A "$CACHE" 2>/dev/null)" ]; then          # keep unfinished prepared data, hashed
    rm -rf "$CARRY.new" && cp -a "$CACHE" "$CARRY.new" && (cd "$CARRY.new" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS) \
        && rm -rf "$CARRY" && mv "$CARRY.new" "$CARRY" && cp "$CARRY/SHA256SUMS" "$ROOT/logs/prep_carry_$SLURM_JOB_ID.sha256" \
        && echo "kept prepared data in $CARRY (manifest sha256 $(sha256sum "$CARRY/SHA256SUMS" | cut -c1-16))"
fi
rm -rf "$CACHE"
[ $rc -eq 0 ] && { $PY scripts/research/PB_COR_analysis.py --root "$RUN" --refs "$ROOT/design2" --calib-file "$CALIB" --calib-plan "$CALIB_PLAN" --out "$RUN/analysis" > "$RUN/analysis.log" 2>&1; echo "analysis rc=$?"; }
echo "end $(date)"; exit $rc
