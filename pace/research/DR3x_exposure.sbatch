#!/bin/bash
#SBATCH --job-name=DR3x-exposure
#SBATCH --no-requeue
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 0:40:00
# DR3x per-seed exposure counts (CPU, no model; notes/research/DR3x_design.md, section 2.4): DR3's 115 coupling-arm
# training sets (UNITS=dr3, the default; UNITS=all adds the withdrawn option's 64, 179 in all). About 32 s a unit on
# one core; 115 units on 8 cores about 8 minutes. Per-unit save and resume. NOT SUBMITTED: specification only.
#   sbatch -A coc -q coc-ice --nice=1000 --deadline=2026-12-16T17:00:00 -o .../logs/exposure_%j.out pace/research/DR3x_exposure.sbatch
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3x
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
"$PY" scripts/research/DR3x_exposure.py "$R/exposure" --procs 8 --units "${UNITS:-dr3}"
