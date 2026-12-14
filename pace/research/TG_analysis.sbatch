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
prep_ok || echo "WARNING: the prepare record is absent, from another commit or another plan; the analysis records this" | tee "$R/ANALYSIS_PREP_WARNING"
# a main job ending after about 20:15 EST on 2026-12-16 leaves this job unrun before the deadline; it can then be run
# locally from the copied-off tree with the same command (record it in TG_runs.md)
"$PY" scripts/research/TG_analysis.py analyse --tg "$R" --dr3 "$DR3" --dr "$DR" --out "$R/analysis"
