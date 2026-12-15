#!/bin/bash
#SBATCH --job-name=PAR-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 0:30:00
#
# PAR analysis (CPU), submitted by pace/research/PAR_submit.sh afterany the plan's model jobs. It reads only cells and
# readouts the per-model gates mark competent; models without a gate or DONE marker are reported as not run or
# unfinished, never as results. Writes ROOT/analysis/<plan>/{metrics.json,report.md,SHA256SUMS}.
set -euo pipefail
EXEC="${PAR_EXEC:?}"; ROOT="${PAR_ROOT:?}"; PLAN="${PAR_PLAN:?}"
# Slurm runs a spooled copy of this script, so the execution directory is checked by path, tag and cleanliness
[[ ! -L "${EXEC}" && "$(cd "${EXEC}" && pwd -P)" == /storage/ice1/2/1/gmat3/research/PAR/exec/research-paperA-robustness-* ]] \
  || { echo "PAR_EXEC is not a per-tag execution directory: refused"; exit 2; }
cd "${EXEC}"
[[ "$(git describe --exact-match --tags HEAD)" == "$(basename "${EXEC}")" ]] || { echo "tag is not the directory name: refused"; exit 2; }
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-robustness-(frozen|deviation)-' \
  || { echo "not at a PAR freeze or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=all)" ]] || { echo "dirty execution directory: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${PAR_SHA:?}" ]] || { echo "execution directory is not at the submitted commit: refused"; exit 2; }
module load anaconda3/2023.03 2>/dev/null || true
export PATH=/storage/ice1/2/1/gmat3/envs/serve2/bin:${PATH} PYTHONPATH="${EXEC}" PYTHONDONTWRITEBYTECODE=1
python -m wf.research.par.items --check
python -m wf.research.par.analysis --root "${ROOT}" --plan "${PLAN}" --archive "${EXEC}/repro/rq2-headline-inputs.tar.gz"
echo "=== PAR analysis ${PLAN} END $(date) ==="
