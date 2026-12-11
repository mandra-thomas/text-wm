#!/bin/bash
#SBATCH --job-name=F1-analysis
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/F1/logs/F1-analysis_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/F1/logs/F1-analysis_%j.err
#
# F1's analysis and automatic report -> analysis/{metrics.json,report.md,SHA256SUMS}. Submit right after the GPU job:
#   sbatch -A coc -p ice-cpu --dependency=afterany:<GPU job> --export=ALL pace/f1_cpu.sbatch
# afterany: an interrupted GPU job still gets its report (incomplete models are named and left out of every reading).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F1
cd "${ROOT}/code"
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export PYTHONPATH="${ROOT}/code"
ITEMS="${ROOT}/items/items_f1.jsonl"
SHA=$(cat "${ROOT}/items/items_f1.sha256")
TAG=$(git describe --tags --match 'research-F1-design-frozen-*' --abbrev=0 HEAD)
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
echo "=== F1 analysis START $(date) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
"${PY}" - "${ROOT}/gates/smoke_gate.json" <<'PY' || { echo "smoke gate absent or failed: no analysis"; exit 0; }
import json, os, sys
p = sys.argv[1]
sys.exit(0 if os.path.exists(p) and json.load(open(p)).get("pass") is True else 1)
PY
"${PY}" -m wf.research.f1c.analysis --items "${ITEMS}" --items-sha "${SHA}" --out-root "${ROOT}" \
  --out-dir "${ROOT}/analysis" --commit "${TAG_COMMIT}"
echo "=== F1 analysis END $(date) ==="
