#!/bin/bash
#SBATCH --job-name=PB-IL3-main
#SBATCH -A coc -q coc-ice -p ice-cpu --cpus-per-task=24 --mem=96G --time=12:00:00 --nice=2000 --deadline=2026-12-16T21:00:00
#SBATCH --no-requeue --output=/storage/ice1/2/1/gmat3/research/PB_IL3/logs/%x_%j.out
# the frozen main plan, resumable (finished runs are kept); the analysis only when every run has finished
source "$1/pace/research/PB_IL3_env.sh" "$1"
git describe --exact-match --tags HEAD | grep -q '^research-PB-IL3-' || { echo "not at a frozen tag"; exit 1; }
$PY -m wf.research.il3.run --plan pace/research/PB_IL3_main.jsonl --out $ROOT/main --workers 24 --stop-at $STOP_AT --max-mb 450
$PY scripts/research/IL3_analysis.py --runs $ROOT/main/runs --population notes/research/PB_IL3_analysis/population_hub.json --dest $ROOT/main/analysis
echo "=== END $(date)"
