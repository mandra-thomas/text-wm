#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/CL2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/CL2/logs/%x_%j.err
# CL2 CPU stages, submitted only by CL2_submit.sh: CL2_STAGE = tests | analysis.
set -euo pipefail
cd "${CL2_CODE:?}"
# shellcheck disable=SC1091
source pace/research/CL2_env.sh
case "${CL2_STAGE:?}" in
  tests)    "${PY}" -m pytest -q -p no:cacheprovider tests/research/test_CL2.py ;;
  analysis) "${PY}" -m wf.research.cl2.analysis --root "${CL2_RUN:?}" --tier "${CL2_TIER:?}" --out "${CL2_RUN}/analysis_${CL2_TIER}" ;;
  *) echo "unknown stage"; exit 2 ;;
esac
echo "=== CL2 ${CL2_STAGE} END $(date) ==="
