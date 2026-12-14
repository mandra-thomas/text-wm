#!/bin/bash
#SBATCH --job-name=ESv2-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#
# ES-v2 analysis (CPU; design section 6), after goal-line scoring (afterany). Reads the gates first: a stopped pilot reads
# E.0; an absent Gate E or a failed part 1 writes that state and no test. Otherwise the outcome rows of every block with
# their qualifiers, nulls included. Writes analysis/job_<id>/ESv2_metrics.json, ESv2_report.md and SHA256SUMS.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
check_probes
# each analysis is kept under its job id (a continuation's analysis never overwrites the first chain's)
OUT=$R/analysis/job_${SLURM_JOB_ID:-local}
"$PY" -m wf.research.esv2.study analysis --root "$R" --probes "$PROBES" --out "$OUT"
cat "$OUT/ESv2_report.md"
