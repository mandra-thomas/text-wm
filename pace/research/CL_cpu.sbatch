#!/bin/bash
#SBATCH --job-name=CL-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/CL/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/CL/logs/%x_%j.err
# CL CPU stages, submitted only by pace/research/CL_submit.sh: CL_STAGE = tests | readout | analysis; CL_RUN; CL_PLAN.
#   tests     the CL test file (CPU, < 2 min)
#   readout   the contrast-blind smoke readout (smoke/readout.json): tokenization, agreement, s/prompt, cost projection
#   analysis  wf.research.cl.analysis for CL_PLAN -> ${CL_RUN}/analysis_${CL_PLAN}/ (metrics.json, report.md, SHA256SUMS)
set -euo pipefail
cd "${CL_CODE:?}"
# shellcheck disable=SC1091
source pace/research/CL_env.sh
RUN="${CL_RUN:?}"
case "${CL_STAGE:?}" in
  tests)    "${PY}" -m pytest -q -p no:cacheprovider tests/research/test_CL.py ;;
  readout)  "${PY}" -m wf.research.cl.smoke --root "${RUN}" --models "${CL_MODELS:?}" ;;
  analysis) "${PY}" -m wf.research.cl.analysis --root "${RUN}" --plan "${CL_PLAN:?}" --out "${RUN}/analysis_${CL_PLAN}" ;;
  *) echo "unknown stage"; exit 2 ;;
esac
echo "=== CL ${CL_STAGE} END $(date) ==="
