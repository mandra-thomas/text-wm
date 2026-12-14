#!/bin/bash
#SBATCH --job-name=W9v2-F1
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W9v2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W9v2/logs/%x_%j.err
# W9 v2 follow-up F1 (post hoc; design note section 13): the CPU house-loop runs of scripts/research/W9v2_followup.py
# over a process pool (one worker per CPU, one thread each), resumable per run (atomic JSON per run, existing runs
# skipped), then the analysis in the same job. Resources from pace/research/W9v2_submit.sh (followup-f1). No GPU.
source "${W9V2_CODE:?}/pace/research/W9v2_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="${W9V2_ROOT}/followup_F1"
mkdir -p "${OUT}"
"${PY}" scripts/research/W9v2_followup.py run --out "${OUT}" --workers "${SLURM_CPUS_PER_TASK:-24}" \
  || { echo "runs incomplete (rerun the same command to resume)"; exit 1; }
"${PY}" scripts/research/W9v2_followup.py analyse --out "${OUT}" --dest "${OUT}/analysis" || { echo "analysis failed"; exit 1; }
echo "=== END $(date) commit ${COMMIT}"
