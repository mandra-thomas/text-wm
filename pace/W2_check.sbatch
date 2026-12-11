#!/bin/bash
#SBATCH --job-name=W2-check
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.err
# W2 CPU check at the frozen tag: unit tests, then scripts/research/W2_check.py (writes gates/data_gate.json).
source /storage/ice1/2/1/gmat3/research/W2/code/pace/W2_env.sh
"${PY}" -m pytest -q tests/test_w2.py
"${PY}" scripts/research/W2_check.py
echo "=== END $(date) ==="
