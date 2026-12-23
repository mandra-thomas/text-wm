#!/bin/bash
#SBATCH --job-name=EXP1b-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/EXP1b_analysis_%j.out
#SBATCH --error=logs/EXP1b_analysis_%j.err
#
# EXP1b analysis (CPU), submitted by pace/EXP1b_submit.sh analysis. Environment as in pace/EXP1b_gpu.sbatch. Runs
# once: refuses if analysis/metrics.json exists. The flags below are wf.research.lsqb.analysis's command line
# (checked by tests/test_lsqb_e2e.py, which runs the analysis with exactly these flags).
set -euo pipefail
ROOT="${EXP1B_ROOT:?}"; CODE="${EXP1B_CODE:?}"; SERVE="${EXP1B_SERVE_ENV:?}"; METRICS="${EXP1B_EXP1_METRICS:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1b_parameters.md"
RECORD_REL="${EXP1B_RECORD_REL:-notes/research/paperA_cpu/designs/EXP1b_run_condition.json}"   # D-G1: a committed record of this folder
[[ "${RECORD_REL}" =~ ^notes/research/paperA_cpu/designs/EXP1b_run_condition[A-Za-z0-9._-]*\.json$ ]] \
  || { echo "EXP1B_RECORD_REL ${RECORD_REL} is not an EXP1b run-condition record path: refused"; exit 2; }
cd "${CODE}"
git tag --points-at HEAD | grep -qE '^research-EXP1b-state-posterior-(params|runcond|deviation)-' \
  || { echo "HEAD is not at an EXP1b params, run-condition or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}"
unset WF_LSQ_TEST WF_LSQB_TEST
activate_serve
python -m wf.research.lsqb.guard --code "${CODE}" --exp1-metrics "${METRICS}" --record "${RECORD_REL}"
[[ ! -f "${ROOT}/analysis/metrics.json" ]] || { echo "the analysis has already run once: refused"; exit 2; }
python -m wf.research.lsqb.analysis --root "${ROOT}/scores" --params "${PARAMS}" \
  --run-condition "${CODE}/${RECORD_REL}" --exp1-metrics "${METRICS}" --out "${ROOT}/analysis"
echo "=== EXP1b analysis END $(date) commit=$(git rev-parse --short HEAD) ==="
