#!/bin/bash
#SBATCH --job-name=A-gate
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:20:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A_gate_%j.out
#SBATCH --error=logs/A_gate_%j.err
# Workstream A: write a gate file from finished runs (wf/research/gates.py). A_GATE = smoke | pilot.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
activate_serve
python -m wf.research.gates "${A_GATE:?}"
