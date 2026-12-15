#!/bin/bash
#SBATCH -J PAS-MXK-launch
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -t 17:55:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --dependency=singleton
#SBATCH --no-requeue
#SBATCH -o /storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.out
#SBATCH -e /storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.out
# One launcher at a time (singleton); each queues its successor at the start, so one lost to a node failure is replaced. The checks in
# MXK_env.sh come first and the successor waits ten minutes, so a broken checkout or script cannot start a chain of failing jobs.
source "${MXK_CODE_HINT:?}/pace/research/MXK_env.sh"
if (( $(date +%s) < $(date -d '2026-12-16 20:30' +%s) )) && ! grep -qE '^(ALL DONE|NOT RUN)' "${MXK_BASE}/STATUS.txt" 2>/dev/null; then
  env -u TMPDIR sbatch --parsable --export=ALL --begin=now+10minutes "${MXK_CODE}/pace/research/MXK_launch.sbatch" || echo "no successor queued"
fi
exec "${PY}" -u "${MXK_CODE}/pace/research/MXK_launch.py"
