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
  read -r P S PLAN KIND BASE <<< "${spec}"
  pin=$(tr ';' '\n' <<< "${X34V2_PINS:?}" | awk -F= -v r="${run}" '$1 == r {print $2}')
  [[ -n "${pin}" && "${pin}" == "${S}" ]] || { echo "run ${run}: pinned SHA '${pin}' differs from the gate's ${S}: refused"; exit 2; }
  python -m wf.research.x34v2.score check-gates --root "${R2}" --run "${run}" --items-sha "${pin}" --prompt-variant "${V}" \
    --model "${M}" --commit "${X34V2_COMMIT}" \
    || { echo "run ${run}: gates do not pass: refused (nothing scored)"; exit 2; }
  args+=(--run "${run}" --items "${P}" --items-sha "${pin}" --plan "${PLAN}" --manifest "${R2}/manifests/${BASE}.json")
done
# time guard (review P4, P5): the job's own end time from Slurm, used only if it parses to a time after now (an empty
# squeue reply must not become midnight); else start + limit. Scoring stops 10 minutes before the earlier of that and
# the deadline minus the readout's reserve, and refuses to start with less than 15 minutes of room.
NOW=$(date +%s)
ENDS=$(squeue -h -j "${SLURM_JOB_ID}" -o %e 2>/dev/null || true)
END=""
if [[ -n "${ENDS}" && "${ENDS}" != "N/A" ]]; then END=$(date -d "${ENDS}" +%s 2>/dev/null || true); fi
if ! [[ "${END}" =~ ^[0-9]+$ ]] || (( END <= NOW )); then END=$(( NOW + ${X34V2_LIMIT_S:?} )); fi
DL=$(( $(date -d "${X34V2_DEADLINE}" +%s) - READOUT_RESERVE_S ))
STOP=$(( (END < DL ? END : DL) - 600 ))
(( STOP - NOW >= 900 )) || { echo "less than 15 minutes of scoring time before ${X34V2_DEADLINE} minus the readout reserve: refused"; exit 2; }
echo "model=${M} variant=${V} runs=[${X34V2_RUNS}] stop_at=$(date -d "@${STOP}")"
rc=0
# v2core, v2ext and v2rob fix their own readouts (R1+R2 on the core, R2 elsewhere); v1's runs use READOUTS
python -m wf.research.x34v2.score eval --model "${M}" "${args[@]}" --readouts "${READOUTS}" --prompt-variant "${V}" \
  --out-root "${R2}" --stop-at "${STOP}" || rc=$?
echo "=== X34v2 score ${M} END $(date) rc=${rc} (0 complete, 3 stopped by the time guard or incomplete) ==="
exit ${rc}
