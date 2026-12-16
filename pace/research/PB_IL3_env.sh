# PB-IL3 shared preamble: an immutable checkout (first argument), one thread per worker, stop time 10 min before the limit.
set -euo pipefail
cd "${1:?code directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export ROOT=/storage/ice1/2/1/gmat3/research/PB_IL3 PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
COMMIT="$(git rev-parse HEAD)"; export COMMIT
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
END=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p')
STOP_AT=$(( $(date -d "$END" +%s) - 600 )); DL=$(( $(date -d "2026-12-16 06:50:00 EST" +%s) ))
(( STOP_AT > DL )) && STOP_AT=$DL
export STOP_AT
echo "=== $SLURM_JOB_NAME $SLURM_JOB_ID START $(date) $(hostname) commit $COMMIT tag $(git describe --exact-match --tags HEAD 2>/dev/null || echo none) stop $(date -d @$STOP_AT)"
