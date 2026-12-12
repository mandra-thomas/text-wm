#!/bin/bash
#SBATCH --job-name=B7Bt-analysis
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/B7Bt/logs/analysis_%j.out
# B7Bt analysis (design section 9): B2's frozen analysis on the 7B runs, plus B7Bt's additions. Runs after the main job
# ends; no training follows it. With a failed or absent calibration gate it writes nothing.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B7Bt
cd $R/code
PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1 /storage/ice1/2/1/gmat3/envs/train/bin/python scripts/research/B7Bt_analysis.py \
  $R/runs /storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl $R/analysis --gate $R/calib/gate.json \
  --b2-root /storage/ice1/2/1/gmat3/research/B2/runs
