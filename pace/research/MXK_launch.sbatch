#!/bin/bash
#SBATCH -J PAS-MXK-launch
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -t 17:55:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --dependency=singleton
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.out
#SBATCH -e /storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.out
# One launcher at a time (singleton). It queues its successor only in its last hour (MXK_launch.py), so MXK holds one submit slot and not
# two; one lost to a node failure is requeued by Slurm in the same slot.
source "${MXK_CODE_HINT:?}/pace/research/MXK_env.sh"
exec "${PY}" -u "${MXK_CODE}/pace/research/MXK_launch.py"
