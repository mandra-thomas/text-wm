#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
# RB frozen analysis (CPU), submitted by RB_submit.sh analysis. Each model is analysed once, when its data are complete.
set -euo pipefail
cd "${RB_EXEC:?}"
[[ "$(git describe --exact-match --tags HEAD)" == "${RB_TAG:?}" && -z "$(git status --porcelain)" ]] || { echo refused; exit 2; }
export PYTHONPATH="${RB_EXEC}" PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
"${PY}" -m wf.research.rb.frozen --check
"${PY}" -m wf.research.rb.analysis --root "${RB_ROOT:?}" ${RB_FINAL:+--final}
