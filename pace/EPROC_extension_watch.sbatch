#!/usr/bin/env bash
#SBATCH --job-name=EPROC-extension-supervisor
#SBATCH --partition=ice-cpu
#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --no-requeue
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
exec "${2:?absolute interpreter}" -m pace.EPROC_extensions --config "${1:?absolute configuration}" run
