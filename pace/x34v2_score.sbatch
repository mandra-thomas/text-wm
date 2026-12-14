#!/bin/bash
#SBATCH --job-name=X34v2-score
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/X34v2_score_%j.out
#SBATCH --error=logs/X34v2_score_%j.err
#
# X34 v2 evaluation scoring for ONE model (X34V2_MODEL) over the runs in X34V2_RUNS, with the SHA-256 of each run's
# items pinned by the submit helper in X34V2_PINS ("run=sha;run=sha"). Refuses to start unless, for every run, the build
# gate, that run's tokenization check (this prompt variant) and the smoke gate say pass for exactly that SHA. Resumable
# (completed keys are skipped); a time guard stops cleanly 10 minutes before the job's end or the deadline, whichever is
# first, and leaves partial.json. Submitted by pace/x34v2_submit.sh (-p ice-gpu, -t from the costing, --constraint).
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/x34v2_common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
use_env gpu
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
M="${X34V2_MODEL:?}"; V="${X34V2_VARIANT:-primary}"
args=()
for run in ${X34V2_RUNS:?}; do
  spec=$(run_spec "${run}")
  read -r P S PLAN KIND <<< "${spec}"
  pin=$(tr ';' '\n' <<< "${X34V2_PINS:?}" | awk -F= -v r="${run}" '$1 == r {print $2}')
  [[ -n "${pin}" && "${pin}" == "${S}" ]] || { echo "run ${run}: pinned SHA '${pin}' differs from the gate's ${S}: refused"; exit 2; }
  python -m wf.research.x34v2.score check-gates --root "${R2}" --run "${run}" --items-sha "${pin}" --prompt-variant "${V}" \
    || { echo "run ${run}: gates do not pass: refused (nothing scored)"; exit 2; }
  args+=(--run "${run}" --items "${P}" --items-sha "${pin}" --plan "${PLAN}" --manifest "${R2}/manifests/${run}.json")
done
# time guard: the job's own end time from Slurm (or start + limit), and the deadline; stop 10 minutes before the first
END=$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s 2>/dev/null || true)
[[ "${END}" =~ ^[0-9]+$ ]] || END=$(( $(date +%s) + ${X34V2_LIMIT_S:?} ))
DL=$(date -d "${X34V2_DEADLINE}" +%s)
STOP=$(( (END < DL ? END : DL) - 600 ))
echo "model=${M} variant=${V} runs=[${X34V2_RUNS}] stop_at=$(date -d "@${STOP}")"
rc=0
python -m wf.research.x34v2.score eval --model "${M}" "${args[@]}" --readouts "${READOUTS}" --prompt-variant "${V}" \
  --out-root "${R2}" --stop-at "${STOP}" || rc=$?
echo "=== X34v2 score ${M} END $(date) rc=${rc} (0 complete, 3 stopped by the time guard or incomplete) ==="
exit ${rc}
