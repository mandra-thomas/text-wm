#!/bin/bash
#SBATCH --job-name=W2-analysis
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.err
# W2 analysis and report (CPU): scripts/research/W2_analysis.py writes $W2_OUT/analysis/.
source /storage/ice1/2/1/gmat3/research/W2/code/pace/W2_env.sh
"${PY}" scripts/research/W2_analysis.py --out "${W2_OUT}/analysis"
echo "=== END $(date) ==="
