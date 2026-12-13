#!/bin/bash
#SBATCH --job-name=W2s2-analysis
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.err
# W2s2 analysis and automatic report (CPU): analysis/W2s2_metrics.json, W2s2_report.md, SHA256SUMS.
source "${W2S2_CODE:-/storage/ice1/2/1/gmat3/research/W2s2/code}/pace/W2s2_env.sh"
"${PY}" scripts/research/W2s2_analysis.py --out "${W2S2_ROOT}/analysis"
echo "=== END $(date) ==="
