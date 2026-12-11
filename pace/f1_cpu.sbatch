#!/bin/bash
#SBATCH --job-name=F1-cpu
#SBATCH --no-requeue
#SBATCH --nice=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/F1_cpu_%j.out
#SBATCH --error=logs/F1_cpu_%j.err
#
# F1 CPU steps (notes/research/f1_coherence_design.md, section 12):
#   F1_MODE=gate     the smoke gate; the only writer of gates/smoke_gate.json; exits non-zero when the gate fails
#   F1_MODE=analyse  the analysis and its automatic report -> analysis/{metrics.json,report.md,SHA256SUMS}
#   sbatch -A coc -p ice-cpu -t 0:30:00 --export=ALL pace/f1_cpu.sbatch   (variables before the command)
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F1
cd "${ROOT}/code"
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export PYTHONPATH="${ROOT}/code"
ITEMS="${ROOT}/items/items_f1.jsonl"
SHA=$(cat "${ROOT}/items/items_f1.sha256")
TAG=$(git describe --tags --match 'research-F1-design-frozen-*' --abbrev=0 HEAD)
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
echo "=== F1 ${F1_MODE:?} START $(date) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
case "${F1_MODE}" in
  gate)
    "${PY}" -m wf.research.f1c.gate --smoke-root "${ROOT}" --items "${ITEMS}" --items-sha "${SHA}" \
      --limit "${F1_LIMIT:?}" --groups "${F1_GROUPS:?}" --job-limit-h "${F1_JOB_LIMIT_H:?}" \
      --cap-left-h "${F1_CAP_LEFT_H:?}" --commit "${TAG_COMMIT}" --out "${ROOT}/gates/smoke_gate.json"
    ;;
  analyse)
    "${PY}" - "${ROOT}/gates/smoke_gate.json" <<'PY' || { echo "smoke gate absent or failed: no analysis"; exit 0; }
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)
PY
    "${PY}" -m wf.research.f1c.analysis --items "${ITEMS}" --items-sha "${SHA}" --out-root "${ROOT}" \
      --out-dir "${ROOT}/analysis" --commit "${TAG_COMMIT}"
    ;;
  *) echo "unknown F1_MODE ${F1_MODE}" >&2; exit 2 ;;
esac
echo "=== F1 ${F1_MODE} END $(date) ==="
