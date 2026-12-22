#!/bin/bash
#SBATCH --job-name=PB-ST-main
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=72G
#SBATCH --nice=2000
#SBATCH --no-requeue
#SBATCH --time=02:30:00
# time: calibration 3's measured block (data 172 s, phase 0 681 s, phase 1 692 s) x 4 blocks of 8 seeds = 103 min,
# x1.3 = 134 min, plus the 15-minute stop margin = 149 min (design, section 10)
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PB_ST/logs/%x-%j.out
# One PB-ST run list on one node. Environment: CODE (checkout), RUNLIST, POST (optional command run afterwards).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/PB_ST
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PBST_CACHE=/tmp/pbst_${SLURM_JOB_ID}
trap 'rm -rf "$PBST_CACHE"' EXIT
cd "$CODE"
export PBST_COMMIT=$(git rev-parse HEAD)
if [[ "${NEED_TAG:-1}" == 1 ]]; then
  git tag --points-at HEAD | grep -q '^research-PB-ST-frozen-' || { echo "HEAD is not at the freeze tag: no work done"; exit 3; }
fi
T=$(squeue -h -j "$SLURM_JOB_ID" -o %e); END=$(date -d "$T" +%s)
echo "job $SLURM_JOB_ID on $(hostname) commit $PBST_COMMIT ends $T list $RUNLIST"
rc=0
"$PY" -m wf.research.pbst.batch --runlist "$RUNLIST" --root "$R" --items notes/research/PB_ST_items.json --workers 24 \
      --end-epoch "$END" --margin 900 --max-gb 1.0 --all-done "$R/main/ALL_DONE" || rc=$?
if [[ -n "${POST:-}" ]]; then eval "$POST" || echo "POST failed"; fi
du -sh "$R"; echo "end rc=$rc $(date)"; exit $rc
