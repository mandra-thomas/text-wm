#!/bin/bash
#SBATCH --job-name=TG-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 0:45:00
# TG analysis (CPU; notes/research/TG_design.md, sections 7 to 9): every finished run of the plan, both platforms.
source pace/research/TG_env.sh
"$PY" scripts/research/TG_analysis.py analyse --tg "$R" --dr3 "$DR3" --dr "$DR" --out "$R/analysis"
