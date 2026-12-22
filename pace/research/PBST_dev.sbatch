#!/bin/bash
#SBATCH --job-name=PB-ST-dev
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --nice=2000
#SBATCH --no-requeue
#SBATCH --time=00:45:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PB_ST/logs/%x-%j.out
# PB-ST planted rerun (design, section 8.0): confusion tables, b and the seed count; planted competence (8.6). NumPy only,
# no model is trained and no study data are read. Environment: CODE (immutable exec checkout at the dev tag).
set -euo pipefail
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
O=/storage/ice1/2/1/gmat3/research/PB_ST/dev/planted2
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE"; mkdir -p "$O"
echo "job $SLURM_JOB_ID on $(hostname) commit $(git rev-parse HEAD) $(date)"
"$PY" scripts/research/PBST_planted_competence.py notes/research/PB_ST_items.json "$O/competence_planted.json" 20 32 24
"$PY" scripts/research/PBST_confusion.py run notes/research/PB_ST_items.json "$O" --reps 20 --seeds 32,48,64 --noise 1,1.5,2 --workers 24
"$PY" scripts/research/PBST_confusion.py decide "$O"
echo "end $(date)"
