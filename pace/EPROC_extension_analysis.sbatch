#!/usr/bin/env bash
#SBATCH --job-name=EPX-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
CODE="${EPROC_CODE:?}"; ROOT="${EPROC_ROOT:?}"; MODEL="${EPROC_MODEL:?}"
STAGE="${EPROC_STAGE:?}"; REVISION="${EPROC_COMMIT:?}"; SERVE="${EPROC_SERVE_ENV:?}"
cd "$CODE"
[[ "$(git rev-parse HEAD)" == "$REVISION" ]] || { echo 'Wrong code commit'; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo 'Tracked checkout changed'; exit 2; }
[[ ! -e pace/pace.env && ! -L pace/pace.env ]] || exit 2
source "$CODE/pace/_common.sh"
export SERVE_ENV="$SERVE" PYTHONPATH="$CODE" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/eproc_mpl_${SLURM_JOB_ID:?}"
activate_serve
exec python -m pace.EPROC_extensions --config "${EPROC_CONFIG:?}" worker
