#!/bin/bash
#SBATCH --job-name=RO-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --gres=gpu:1
#
# RO GPU job (notes/research/RO_design.md §9), submitted only by pace/RO_submit.sh, which sets -A, -q, -p, -t, --mem,
# --constraint, --nice, --deadline, --output and these variables:
#   RO_EXEC        the per-tag execution folder (the helper's own checkout); RO_EXPECT_TAG its tag
#   RO_STAGE       smoke | main
#   RO_MODELS      space-separated roster tags, run one after another on this GPU
#   RO_PROJ        main: space-separated projected seconds per model (same order), from the smoke's cost projection
#   RO_PLAN        lean | minimal | preferred | expanded (main); RO_RUN output folder name under runs/ (main)
#   RO_MARGIN      seconds kept free before the job's real end
# The job's real end is the earliest of Slurm's granted end time (which --time-min may have shortened), the start plus
# the requested limit, and the deadline 2026-12-16T21:00:00 (review 1). smoke: each model gets an equal fixed slot;
# main: each model stops early enough to leave every later model its projected time. Every stage resumes from its
# saved generations and writes DONE.json and block markers atomically; a model stopped by its time guard exits 3.
source "${RO_EXEC:?}/pace/RO_env.sh"
START=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv || true
MARGIN="${RO_MARGIN:-240}"
END_SLURM=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null | head -1 || true)
END_S=$(date -d "${END_SLURM}" +%s 2>/dev/null || echo "")
DEADLINE_S=$(date -d "2026-12-16T21:00:00" +%s)
END=${DEADLINE_S}
if [[ -n "${END_S}" ]] && (( END_S < END )); then END=${END_S}; fi
if [[ -n "${RO_LIMIT_S:-}" ]] && (( START + RO_LIMIT_S < END )); then END=$(( START + RO_LIMIT_S )); fi
echo "=== granted end ${END_SLURM:-unknown}; using end $(date -d @"${END}") ($(( END - START ))s from start) ==="
read -r -a MODELS <<< "${RO_MODELS:?}"
read -r -a PROJ <<< "${RO_PROJ:-}"
SHARED=(); for m in "${MODELS[@]}"; do [[ "$(ro_weights_of "${m}")" == shared ]] && SHARED+=("${m}"); done
(( ${#SHARED[@]} == 0 )) || ro_check_shared "${SHARED[@]}"
rc=0
n=${#MODELS[@]}
SLOT=$(( (END - MARGIN - START) / n ))
for k in "${!MODELS[@]}"; do
  m="${MODELS[$k]}"
  if [[ "${RO_STAGE}" == smoke ]]; then
    stop=$(( START + (k + 1) * SLOT ))
  else
    later=0; for ((j = k + 1; j < n; j++)); do later=$(( later + ${PROJ[$j]:-900} )); done
    stop=$(( END - MARGIN - later ))
  fi
  now=$(date +%s)
  if (( now + 120 > stop )); then echo "STOP before ${m}: $(( stop - now ))s left in its slot"; rc=3; continue; fi
  echo "=== ${m} $(date) stop at $(date -d @"${stop}") ==="
  if [[ "$(ro_weights_of "${m}")" == local ]]; then
    ro_fetch_local "${m}" || { echo "=== ${m}: download or verification failed"; rc=4; ro_cleanup_local; continue; }
  fi
  CACHE=$(ro_cache_for "${m}")
  set +e
  if [[ "${RO_STAGE}" == smoke ]]; then
    HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.ro.smoke run --model "${m}" --out "${RO_RUNS}/smoke/${RO_TAG}/${m}" \
      --stop-at "${stop}"
  else
    HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.ro.job --model "${m}" --plan "${RO_PLAN:?}" \
      --run "${RO_RUNS}/${RO_RUN:?}" --stop-at "${stop}"
  fi
  r=$?
  set -e
  ro_cleanup_local
  echo "=== ${m} exit ${r} $(date) ==="
  if (( r != 0 )); then rc=${r}; fi
done
if [[ "${RO_STAGE}" == smoke ]]; then  # also run as its own CPU job afterany (survives a killed GPU job)
  "${PY}" -m wf.research.ro.smoke readout --dir "${RO_RUNS}/smoke/${RO_TAG}" --models "${MODELS[@]}" \
    --out "${RO_RUNS}/smoke/${RO_TAG}/smoke_gate.json" || rc=$?
fi
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s ==="
exit "${rc}"
