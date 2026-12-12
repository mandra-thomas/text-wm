#!/bin/bash
#SBATCH --job-name=W2s-analysis
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:45:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.err
source "${W2S_CODE:-/storage/ice1/2/1/gmat3/research/W2s/code}/pace/W2s_env.sh"  # W2s-D1
"${PY}" scripts/research/W2s_analysis.py --out "${W2S_ROOT}/analysis"
echo "=== END $(date) ==="
