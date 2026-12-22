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
# time: calibration 3's measured block (data 172 s, phase 0 692 s, phase 1 692 s) x 4 blocks of 8 seeds = 104 min,
# x1.3 = 135 min, plus the 15-minute stop margin = 150 min (design, section 10)
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PB_ST/logs/%x-%j.out
# One PB-ST run list on one node. Environment: CODE (checkout), POST (optional command run afterwards); RUNLIST only
# with NEED_TAG=0 (development). With NEED_TAG=1 (default) HEAD must be the freeze tag's commit, the checkout clean, and
# the run list is the checkout's main list with the SHA-256 of design section 10 (review N2).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/PB_ST
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PBST_CACHE=/tmp/pbst_${SLURM_JOB_ID}
trap 'rm -rf "$PBST_CACHE"' EXIT
cd "$CODE"
export PBST_COMMIT=$(git rev-parse HEAD)
TAG=research-PB-ST-frozen-2026-12-22
RL_SHA=b4ea1586f2c0a2f62d4714816705a9dab7ea2f6836bb9c990f775bc3498002ad
if [[ "${NEED_TAG:-1}" == 1 ]]; then
  [[ "$PBST_COMMIT" == "$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" || echo none)" ]] \
    || { echo "HEAD is not the commit of $TAG: no work done"; exit 3; }
  [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "checkout is not clean: no work done"; exit 3; }
  RUNLIST=$CODE/notes/research/PB_ST_runlist_main.jsonl
  [[ "$(sha256sum "$RUNLIST" | cut -d' ' -f1)" == "$RL_SHA" ]] || { echo "run list SHA-256 mismatch: no work done"; exit 3; }
fi
T=$(squeue -h -j "$SLURM_JOB_ID" -o %e); END=$(date -d "$T" +%s)
echo "job $SLURM_JOB_ID on $(hostname) commit $PBST_COMMIT ends $T list $RUNLIST"
rc=0
"$PY" -m wf.research.pbst.batch --runlist "$RUNLIST" --root "$R" --items notes/research/PB_ST_items.json --workers 24 \
      --end-epoch "$END" --margin 900 --max-gb 1.0 --all-done "$R/main/ALL_DONE" || rc=$?
if [[ -n "${POST:-}" ]]; then eval "$POST" || echo "POST failed"; fi
du -sh "$R"; echo "end rc=$rc $(date)"; exit $rc
