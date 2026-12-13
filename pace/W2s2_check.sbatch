#!/bin/bash
#SBATCH --job-name=W2s2-check
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:45:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.err
# W2s2 CPU data gate at the frozen tag: unit tests (W2s2, W2s, W2), then scripts/research/W2s2_check.py
# (gates/data_gate.json, written once).
source "${W2S2_CODE:-/storage/ice1/2/1/gmat3/research/W2s2/code}/pace/W2s2_env.sh"
"${PY}" -m pytest -q tests/test_w2s2.py tests/test_w2s.py tests/test_w2.py
"${PY}" scripts/research/W2s2_check.py
echo "=== END $(date) ==="
