#!/bin/bash
#SBATCH --job-name=EXP1-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/EXP1_analysis_%j.out
#SBATCH --error=logs/EXP1_analysis_%j.err
#
# EXP1 analysis (CPU), submitted by pace/EXP1_submit.sh (afterany the model jobs, or alone with "analysis"). Runs once
# (section 14): it refuses while any model of MODELS is incomplete and not marked "not run (budget)" (the analysis code
# itself refuses; nothing is written then), and refuses if metrics.json already exists. Environment as in
# pace/EXP1_gpu.sbatch (EXP1_ROOT, EXP1_CODE, EXP1_SERVE_ENV), plus EXP1_LS_ROOT, the stored LS run root
# (research_2026-12/LS, holding evaluation/<model>/ and practice/<model>/scores.jsonl) for the 6.5 bridge (review M4).
# No cluster path is written here.
set -euo pipefail
ROOT="${EXP1_ROOT:?}"; CODE="${EXP1_CODE:?}"; SERVE="${EXP1_SERVE_ENV:?}"; LS_ROOT="${EXP1_LS_ROOT:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1_parameters.md"
cd "${CODE}"
git tag --points-at HEAD | grep -qE '^research-EXP1-house-qfree-(params|deviation)-' \
  || { echo "HEAD is not at an EXP1 addendum or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}"
unset WF_LSQ_TEST
activate_serve
[[ ! -f "${ROOT}/analysis/metrics.json" ]] || { echo "the analysis has already run once: refused"; exit 2; }
python -m wf.research.ls.frozen --check "${ROOT}/items"
python -m wf.research.lsq.analysis --root "${ROOT}/scores" --params "${PARAMS}" --ls-root "${LS_ROOT}" \
  --out "${ROOT}/analysis"
echo "=== EXP1 analysis END $(date) commit=$(git rev-parse --short HEAD) ==="
