#!/usr/bin/env bash
#SBATCH --job-name=EPROC-analysis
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
git tag --points-at HEAD | grep -q '^research-EPROC-pilot-frozen-' || { echo 'Missing reviewed pilot tag'; exit 2; }
source "$CODE/pace/_common.sh"
export SERVE_ENV="$SERVE" PYTHONPATH="$CODE" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/eproc_mpl_${SLURM_JOB_ID:?}"
activate_serve
python -m pace.EPROC_control analyze --root "$ROOT" --model "$MODEL" --stage "$STAGE"
