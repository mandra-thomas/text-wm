#!/bin/bash
#SBATCH --job-name=F1-build
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/F1/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/F1/logs/%x_%j.err
#
# F1 CPU work that needs no model: F1_STEP=tests (with real TextWorld worlds) | build | power
#   F1_STEP=build sbatch -A coc -p ice-cpu -t 1:00:00 --export=ALL pace/f1_build.sbatch
# The TextWorld environment is F2's (read only): TextWorld 1.8.0, Python 3.11.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F1
PY=/storage/ice1/2/1/gmat3/research/F2/twenv/bin/python
cd "${ROOT}/code"
export PYTHONPATH="${ROOT}/code" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "=== F1 ${F1_STEP:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
case "${F1_STEP}" in
  tests) F1_TW_TEST=1 "${PY}" -m pytest -q -p no:cacheprovider tests/test_f1c.py ;;
  build) "${PY}" -m wf.research.f1c.build --n-worlds 320 --cache "${TMPDIR:-/tmp}/f1cache_${SLURM_JOB_ID}" \
           --out-dir "${ROOT}/items" --workers 8 ;;
  power) "${PY}" scripts/research/f1_power.py --reps 200 > "${ROOT}/analysis/power_x2size.txt" &
         "${PY}" scripts/research/f1_power.py --reps 200 --dz 0.5 0.4 > "${ROOT}/analysis/power_weak.txt" & wait
         cat "${ROOT}"/analysis/power_*.txt ;;
  *) echo "unknown F1_STEP"; exit 2 ;;
esac
echo "=== F1 ${F1_STEP} END $(date) ==="
