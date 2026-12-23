#!/bin/bash
#SBATCH -J TJF-nullsim
#SBATCH -p ice-cpu
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/tjf_null_sim_%j.out
# CPU only. Run from a copy of the checkout under the cluster's cpujobs/TJF folder; resumable (per-seed checkpoint).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git rev-parse HEAD > null_sim.commit
.venv/bin/python scripts/tjf_null_sim.py --seeds 200 --B 2000 --out null_sim.json
