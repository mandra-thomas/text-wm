#!/bin/bash
#SBATCH --job-name=W6e-pilot
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --nice=600
#SBATCH --no-requeue
#SBATCH --deadline=2026-12-16T06:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W6/logs/%x-%j.out
#
# W6e, before the freeze (notes/research/W6e_design.md, section 9): the CPU tests, then the dose pilot, which trains and
# reads only the in-distribution control (r46) on pilot seeds 910-913 and prints competence quantities only.
set -uo pipefail
BASE=${W6E_BASE:-/storage/ice1/2/1/gmat3/research/W6/e}
CODE=$BASE/code; OUT=$BASE/pilot
PY=${PY:-/storage/ice1/2/1/gmat3/envs/train/bin/python}
export W6_PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
export PYTHONPATH=$CODE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE" || exit 2
echo "[W6e-pilot] job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
if [[ "${SKIP_TESTS:-0}" != 1 ]]; then
  "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w6e.py 2>&1 | tail -25
  rc=${PIPESTATUS[0]}; echo "[W6e-pilot] tests exit $rc"
  [[ $rc == 0 ]] || { echo "[W6e-pilot] tests failed: no pilot (added after the pilot ran, review finding 6)"; exit 5; }
fi
if [[ "${TESTS_ONLY:-0}" == 1 ]]; then exit 0; fi
"$PY" scripts/research/W6e_pilot.py --out "$OUT" --probes "$W6_PROBES" --workers "${SLURM_CPUS_PER_TASK:-4}"
du -sh "$BASE" 2>/dev/null || true
