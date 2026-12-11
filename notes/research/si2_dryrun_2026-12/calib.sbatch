#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2-calib
#SBATCH -t 2:00:00 --cpus-per-task=16 --mem=32G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2/dryrun/calib_%j.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/storage/ice1/2/1/gmat3/research/SI2/dryrun
cd "$R/code" && export PYTHONPATH=$R/code
/storage/ice1/2/1/gmat3/envs/train/bin/python scripts/research/SI2_calibration.py /storage/ice1/2/1/gmat3/research/SI "$R/calib.json" 1000
