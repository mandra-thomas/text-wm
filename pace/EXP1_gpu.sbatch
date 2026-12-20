#!/bin/bash
#SBATCH --job-name=EXP1-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/EXP1_gpu_%j.out
#SBATCH --error=logs/EXP1_gpu_%j.err
#
# EXP1 (notes/research/paperA_cpu/designs/EXP1_house_question_free.md): ONE model per job, submitted by
# pace/EXP1_submit.sh only (it sets the partition, the one-type GPU constraint, --time, --mem and the environment).
# No cluster path is written here; every path comes from the environment:
#   EXP1_ROOT        study folder on the cluster (items/, scores/<model>/, scores/status/, weights/, analysis/, logs/)
#   EXP1_CODE        the frozen checkout, clean, HEAD exactly at the addendum tag (or a later deviation tag)
#   EXP1_SERVE_ENV   python environment with the pinned stack (torch 2.14.1+cu126, transformers 5.23.0)
#   EXP1_HF_CACHE    shared Hugging Face cache (models whose roster entry says weights = "shared")
#   EXP1_MODEL       roster tag (wf/research/ls/models.py)
#   EXP1_EXPECT_GPU  text the device name must contain (L40S for the 7-9B models, H100 for the 27B and 31B models)
#   EXP1_STAGE       smoke | main
#   EXP1_CEILING_BOUND  1 when this main job's time limit is the budget remainder (clarification 18): at SIGUSR1, two
#                    minutes before the limit, the model is marked "not run (budget)" (a model that still completes
#                    counts as complete) and the next chain step runs at once.
# main jobs end by calling `pace/EXP1_submit.sh next` (exit trap): the sequential chain of clarification 18.
# smoke: tokenization gate, GC, prefix-cache and generation-cache checks, timing -> scores/<model>/smoke/smoke.json.
# main:  practice (gates file written atomically before any evaluation prompt), then evaluation -> DONE.json.
# Every stage resumes from its saved items; a rerun after a timeout repeats nothing. The scorer writes the device name
# at the start and at every resume and refuses to append on another GPU type (section 10).
set -euo pipefail
ROOT="${EXP1_ROOT:?}"; CODE="${EXP1_CODE:?}"; MODEL="${EXP1_MODEL:?}"; STAGE="${EXP1_STAGE:?}"
EXPECT="${EXP1_EXPECT_GPU:?}"; SERVE="${EXP1_SERVE_ENV:?}"; SHARED_CACHE="${EXP1_HF_CACHE:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1_parameters.md"
cd "${CODE}"
# The checkout: clean, at an addendum or deviation tag, with a freeze tag among its ancestors.
git tag --points-at HEAD | grep -qE '^research-EXP1-house-qfree-(params|deviation)-' \
  || { echo "HEAD is not at an EXP1 addendum or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
frozen=0
for t in $(git tag -l 'research-EXP1-house-qfree-design-frozen-*'); do
  git merge-base --is-ancestor "${t}" HEAD && frozen=1
done
[[ "${frozen}" == 1 ]] || { echo "no EXP1 freeze tag is an ancestor of HEAD: refused"; exit 2; }
git ls-files --error-unmatch "${PARAMS}" >/dev/null 2>&1 || { echo "the addendum is not committed: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
unset WF_LSQ_TEST
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.ls.frozen --check "${ROOT}/items"   # the LS items (written by EXP1_submit.sh), equal to frozen.json
python -m wf.research.lsq.params check --params "${PARAMS}"
mkdir -p "${ROOT}/scores" "${ROOT}/weights" "${ROOT}/logs"

WEIGHTS=$(python -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${MODEL}")
LOCAL=""
NEXT_DONE=0
BUDGET_STOP=0   # set by the USR1 trap: no further stage starts in this job (review R2)
chain_next() {  # main jobs only, once: the next step of the sequential chain (pace/EXP1_submit.sh next)
  [[ "${STAGE}" == main && "${NEXT_DONE}" == 0 ]] || return 0
  NEXT_DONE=1
  echo "=== chain: next step $(date) ==="
  EXP1_PREV_MODEL="${MODEL}" bash "${CODE}/pace/EXP1_submit.sh" next || echo "chain step reported a stop (see above)"
}
cleanup() {  # chain step first, so that it is logged before a SIGKILL during the weight removal (review R6)
  chain_next
  if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""
}
on_usr1() {  # two minutes before the time limit
  if [[ "${STAGE}" == main && "${EXP1_CEILING_BOUND:-0}" == 1 && ! -f "${ROOT}/scores/${MODEL}/evaluation/DONE.json" ]]; then
    BUDGET_STOP=1
    echo "=== budget ceiling reached $(date): ${MODEL} marked not run (budget) ==="
    python -m wf.research.lsq.params mark-not-run --params "${PARAMS}" --root "${ROOT}/scores" --model "${MODEL}" \
      --reason budget --detail "{\"rule\": \"ceiling reached at the time limit (clarification 18)\", \"job\": \"${SLURM_JOB_ID:-}\", \"time\": \"$(date -u '+%FT%TZ')\"}" \
      || echo "marker not written (see above)"
    chain_next
  fi
}
run_bg() {  # "$@" in the background with wait, so that the USR1 trap runs while it works (review R2: a foreground
  # command, such as the weight download, would defer the trap until it exits)
  "$@" &
  local pid=$! rc
  while true; do
    rc=0; wait "${pid}" || rc=$?
    kill -0 "${pid}" 2>/dev/null || break      # a wait cut short by a trapped signal: wait again
  done
  if (( rc > 128 )); then rc=0; wait "${pid}" 2>/dev/null || rc=$?; fi   # R7: the child's own status, not the signal's
  return "${rc}"
}
stop_if_budget() {  # after the USR1 trap marked the model: start nothing more (the next chain step has already run)
  if [[ "${BUDGET_STOP}" == 1 ]]; then echo "=== ${MODEL}: no further stage after the budget marker $(date) ==="; exit 0; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap on_usr1 USR1
if [[ "${WEIGHTS}" == "local" ]]; then   # node-local download, checked against the LS weight manifest
  LOCAL="${TMPDIR:-/tmp}/exp1_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  stop_if_budget
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== EXP1 ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) tag=$(git tag --points-at HEAD | grep -E '^research-EXP1-house-qfree-(params|deviation)-' | paste -sd, -) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
score() {  # in the background with wait (run_bg), so that the USR1 trap runs while python works
  run_bg python -m wf.research.lsq.score --model "${MODEL}" --root "${ROOT}/scores" --params "${PARAMS}" \
    --expect-gpu "${EXPECT}" --stage "$1"
}
case "${STAGE}" in
  smoke)
    score smoke ;;
  main)
    stop_if_budget
    score practice      # writes gates/<model>.json atomically before returning
    stop_if_budget
    [[ -f "${ROOT}/scores/${MODEL}/gates/${MODEL}.json" ]] || { echo "no gates file after practice: refused"; exit 2; }
    score evaluation ;; # clarification 7: always scored once the gates file exists; the analysis reads the gates
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== EXP1 ${STAGE} ${MODEL} END $(date) ==="
