#!/bin/bash
#SBATCH --job-name=OB-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#
# OB analysis (CPU): metrics, automatic report, SHA256SUMS in analysis/. Refuses (nothing computed) until every job in runs/MAIN_JOBS has written runs/MAIN_END.<label>.
source "${OB_CODE:?}/pace/research/OB_common.sh"
[[ -f "$R/analysis/SHA256SUMS" ]] && { echo "a report exists; move analysis/ aside to re-analyse"; exit 0; }
"$TRAIN_PY" -m wf.research.ob.analysis --runs "$R/runs" --eval "$R/items/ob_eval.jsonl" \
    --practice "$R/items/ob_practice.jsonl" --out "$R/analysis"
