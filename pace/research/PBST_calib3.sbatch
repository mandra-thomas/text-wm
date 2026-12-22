#!/bin/bash
#SBATCH --job-name=PB-ST-calib3
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=72G
#SBATCH --nice=2000
#SBATCH --no-requeue
#SBATCH --time=01:10:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PB_ST/logs/%x-%j.out
# PB-ST calibration 3 (design, section 9.1): stage-1 models and the uncoupled and replay stage-2 runs of the recipe
# ladder, neutral line only, then the competence readout and the rung decision (calib3/readout.json, calib3/calib3.json).
# Environment: CODE (immutable exec checkout at the calibration tag).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/PB_ST
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
TAG=research-PB-ST-calib3-2026-12-22
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PBST_CACHE=/tmp/pbst_${SLURM_JOB_ID}
trap 'rm -rf "$PBST_CACHE"' EXIT
cd "$CODE"
export PBST_COMMIT=$(git rev-parse HEAD)
git tag --points-at HEAD | grep -qx "$TAG" || { echo "HEAD is not at $TAG: no work done"; exit 3; }
[[ -z "$(git status --porcelain)" ]] || { echo "checkout is not clean: no work done"; exit 3; }
RUNLIST=$CODE/notes/research/PB_ST_runlist_calib3.jsonl
T=$(squeue -h -j "$SLURM_JOB_ID" -o %e); END=$(date -d "$T" +%s)
echo "job $SLURM_JOB_ID on $(hostname) commit $PBST_COMMIT ends $T list $RUNLIST"
rc=0
"$PY" -m wf.research.pbst.batch --runlist "$RUNLIST" --root "$R" --items notes/research/PB_ST_items.json --workers 24 \
      --end-epoch "$END" --margin 900 --max-gb 1.0 --all-done "$R/calib3/ALL_DONE" || rc=$?
"$PY" scripts/research/PBST_calib3.py read "$R" "$RUNLIST" notes/research/PB_ST_items.json "$R/calib3" || echo "readout failed"
du -sh "$R"; echo "end rc=$rc $(date)"; exit $rc
