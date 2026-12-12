#!/bin/bash
#SBATCH --job-name=W2s-check
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.err
# W2s CPU check at the frozen tag: unit tests (W2s and W2), then scripts/research/W2s_check.py (gates/data_gate.json).
source /storage/ice1/2/1/gmat3/research/W2s/code/pace/W2s_env.sh
"${PY}" -m pytest -q tests/test_w2s.py tests/test_w2.py
"${PY}" scripts/research/W2s_check.py
echo "=== END $(date) ==="
