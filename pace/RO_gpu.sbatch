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
#   RO_PLAN        minimal | preferred | expanded (main)
#   RO_RUN         output folder name under runs/ (main; default "main")
#   RO_LIMIT_S     the job's time limit in seconds; RO_MARGIN seconds kept free at the end; RO_RESERVE seconds kept
#                  per later model (loading, download)
# smoke: neutral line, smoke partition only (wf.research.ro.smoke run), then the CPU readout of every smoke model.
# main, per model: weights (node-local download for stronger models) -> practice rollouts (neutral line) -> the
# competence gate (written once, before any evaluation prompt) -> evaluation rollouts only if the gate passed. Every
# stage resumes from its saved generations and writes DONE.json atomically; a model stopped by the time guard exits 3
# and a resubmission continues it.
source "${RO_EXEC:?}/pace/RO_env.sh"
START=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${RO_LIMIT_S:?}"; MARGIN="${RO_MARGIN:-300}"; RESERVE="${RO_RESERVE:-240}"
read -r -a MODELS <<< "${RO_MODELS:?}"
SHARED=(); for m in "${MODELS[@]}"; do [[ "$(ro_weights_of "${m}")" == shared ]] && SHARED+=("${m}"); done
(( ${#SHARED[@]} == 0 )) || ro_check_shared "${SHARED[@]}"
read -r PRAC_F PRAC_SHA EVAL_F EVAL_SHA < <("${PY}" -c 'from wf.research.ro import config as C; print(C.DATA / C.ITEMS["practice"][0], C.ITEMS["practice"][1], C.DATA / C.ITEMS["eval"][0], C.ITEMS["eval"][1])')
rc=0
n=${#MODELS[@]}
for k in "${!MODELS[@]}"; do
  m="${MODELS[$k]}"
  stop=$(( START + LIMIT_S - MARGIN - RESERVE * (n - k - 1) ))
  now=$(date +%s)
  if (( now + RESERVE > stop )); then echo "STOP before ${m}: $(( stop - now ))s left"; rc=3; break; fi
  echo "=== ${m} $(date) stop at ${stop} ==="
  if [[ "$(ro_weights_of "${m}")" == local ]]; then
    ro_fetch_local "${m}" || { echo "=== ${m}: download or verification failed"; rc=4; ro_cleanup_local; continue; }
  fi
  CACHE=$(ro_cache_for "${m}")
  set +e
  if [[ "${RO_STAGE}" == smoke ]]; then
    HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.ro.smoke run --model "${m}" --out "${RO_RUNS}/smoke/${RO_TAG}/${m}" \
      --stop-at "${stop}"
    r=$?
  else
    RUN="${RO_RUNS}/${RO_RUN:-main}"
    HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.ro.rollout --model "${m}" --items "${PRAC_F}" --items-sha "${PRAC_SHA}" \
      --partition practice --arms neutral --out "${RUN}/practice/${m}" --stop-at "${stop}" --require-clean
    r=$?
    if (( r == 0 )) && [[ ! -f "${RUN}/gates/${m}.json" ]]; then
      mkdir -p "${RUN}/gates"
      "${PY}" -m wf.research.ro.analysis gate --run "${RUN}/practice/${m}" --model "${m}" --out "${RUN}/gates/${m}.json"
      r=$?
    fi
    if (( r == 0 )); then
      EV=$("${PY}" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["evaluate"] is True))' "${RUN}/gates/${m}.json")
      if [[ "${EV}" == 1 ]]; then
        N_EVAL=$("${PY}" -c 'import sys; from wf.research.ro import config as C; print(C.PLANS[sys.argv[1]]["n_eval"])' "${RO_PLAN:?}")
        HF_HUB_CACHE="${CACHE}" "${PY}" -m wf.research.ro.rollout --model "${m}" --items "${EVAL_F}" --items-sha "${EVAL_SHA}" \
          --partition eval --arms aligned,swapped,neutral --n "${N_EVAL}" --out "${RUN}/eval/${m}" --stop-at "${stop}" \
          --require-clean
        r=$?
      else
        echo "=== ${m}: competence gate not passed: evaluation not run (not assessable, competence) ==="
      fi
    fi
  fi
  set -e
  ro_cleanup_local
  echo "=== ${m} exit ${r} $(date) ==="
  if (( r != 0 )); then rc=${r}; fi
done
if [[ "${RO_STAGE}" == smoke ]]; then
  "${PY}" -m wf.research.ro.smoke readout --dir "${RO_RUNS}/smoke/${RO_TAG}" --models "${MODELS[@]}" \
    --out "${RO_RUNS}/smoke/${RO_TAG}/smoke_gate.json" || rc=$?
fi
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s ==="
exit "${rc}"
