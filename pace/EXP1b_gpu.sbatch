#!/bin/bash
#SBATCH --job-name=EXP1b-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/EXP1b_gpu_%j.out
#SBATCH --error=logs/EXP1b_gpu_%j.err
#
# EXP1b (notes/research/paperA_cpu/designs/EXP1b_state_posterior.md): ONE model per job, submitted by
# pace/EXP1b_submit.sh only (it sets the partition, the one-type GPU constraint, --exclude, --time, --mem and the
# environment). No cluster path is written here; every path comes from the environment:
#   EXP1B_ROOT          study folder (scores/<model>/, scores/status/, weights/, logs/, analysis/)
#   EXP1B_CODE          the frozen checkout, clean, HEAD at an EXP1b params, run-condition or deviation tag
#   EXP1B_SERVE_ENV     python environment with the pinned stack (torch 2.14.1+cu126, transformers 5.23.0)
#   EXP1B_HF_CACHE      shared Hugging Face cache (roster weights = "shared")
#   EXP1B_EXP1_METRICS  EXP1's metrics.json (the schedule guard and the run-condition hash)
#   EXP1B_MODEL         roster tag; EXP1B_EXPECT_GPU  L40S | H100; EXP1B_STAGE  smoke | main
# smoke: tokenization gate (refusing), timing on the smoke items -> scores/<model>/smoke/smoke.json.
# main:  practice (gates file written atomically before any evaluation prompt), then evaluation -> DONE.json.
# SIGUSR1 (two minutes before the limit) and SIGTERM are passed to the scorer, which stops between items with exit 3;
# the files are then consistent and `pace/EXP1b_submit.sh main` resumes from the saved items.
set -euo pipefail
ROOT="${EXP1B_ROOT:?}"; CODE="${EXP1B_CODE:?}"; MODEL="${EXP1B_MODEL:?}"; STAGE="${EXP1B_STAGE:?}"
EXPECT="${EXP1B_EXPECT_GPU:?}"; SERVE="${EXP1B_SERVE_ENV:?}"; SHARED_CACHE="${EXP1B_HF_CACHE:?}"
METRICS="${EXP1B_EXP1_METRICS:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/EXP1b_parameters.md"
RECORD_REL="${EXP1B_RECORD_REL:-notes/research/paperA_cpu/designs/EXP1b_run_condition.json}"   # D-G1: a committed record of this folder
[[ "${RECORD_REL}" =~ ^notes/research/paperA_cpu/designs/EXP1b_run_condition[A-Za-z0-9._-]*\.json$ ]] \
  || { echo "EXP1B_RECORD_REL ${RECORD_REL} is not an EXP1b run-condition record path: refused"; exit 2; }
cd "${CODE}"
git tag --points-at HEAD | grep -qE '^research-EXP1b-state-posterior-(params|runcond|deviation)-' \
  || { echo "HEAD is not at an EXP1b params, run-condition or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
for kind in design-frozen params; do
  ok=0
  for t in $(git tag -l "research-EXP1b-state-posterior-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
  [[ "${ok}" == 1 ]] || { echo "no EXP1b ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
done
git ls-files --error-unmatch "${PARAMS}" >/dev/null 2>&1 || { echo "the addendum is not committed: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
unset WF_LSQ_TEST WF_LSQB_TEST
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.lsqb.guard --code "${CODE}" --exp1-metrics "${METRICS}" --record "${RECORD_REL}"
python -m wf.research.lsqb.params check "${PARAMS}" >/dev/null
python -m wf.research.ls.frozen --check "${ROOT}/items"
mkdir -p "${ROOT}/scores" "${ROOT}/weights" "${ROOT}/logs"

# memory check: host memory of the job >= roster mem_gb, GPU memory >= roster gpu_min_gb (decimal GB, as the cards
# are sold: an H100 80GB reports 81559 MiB, which is 85.5 GB but below 80 GiB)
read -r MEM_GB GPU_MIN_GB WEIGHTS < <(python -c 'import sys; from wf.research.ls.models import ROSTER as R; s=R[sys.argv[1]]; print(s.mem_gb, s.gpu_min_gb, s.weights)' "${MODEL}")
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then have_mb="${SLURM_MEM_PER_NODE}"
else have_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo); fi
(( have_mb >= MEM_GB * 1024 )) || { echo "host memory ${have_mb} MB < ${MEM_GB} GB: refused"; exit 2; }
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
awk -v g="${gpu_mib}" -v n="${GPU_MIN_GB}" 'BEGIN{exit !(g * 1048576 >= n * 1e9)}' \
  || { echo "GPU memory ${gpu_mib} MiB < ${GPU_MIN_GB} GB: refused"; exit 2; }

LOCAL=""
CHILD=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
forward() {  # $1 = signal: passed to the running scorer, which stops between items (exit 3)
  echo "=== signal $1 $(date): passed to the scorer ==="
  [[ -n "${CHILD}" ]] && kill -s "$1" "${CHILD}" 2>/dev/null || true
}
run_bg() {  # "$@" in the background with wait, so that the traps run while it works
  "$@" &
  CHILD=$!
  local rc
  while true; do
    rc=0; wait "${CHILD}" || rc=$?
    kill -0 "${CHILD}" 2>/dev/null || break      # a wait cut short by a trapped signal: wait again
  done
  if (( rc > 128 )); then rc=0; wait "${CHILD}" 2>/dev/null || rc=$?; fi   # the child's own status
  CHILD=""
  return "${rc}"
}
trap cleanup EXIT
trap 'forward TERM' TERM
trap 'forward USR1' USR1
if [[ "${WEIGHTS}" == "local" ]]; then   # node-local download, checked against the LS weight manifest
  LOCAL="${TMPDIR:-/tmp}/exp1b_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== EXP1b ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
score() {  # returns 0 (stage done) or 3 (clean stop)
  local rc=0
  run_bg python -m wf.research.lsqb.score --model "${MODEL}" --root "${ROOT}/scores" --params "${PARAMS}" \
    --run-condition "${CODE}/${RECORD_REL}" --exp1-metrics "${METRICS}" --expect-gpu "${EXPECT}" --stage "$1" || rc=$?
  if (( rc == 3 )); then
    echo "=== CLEAN STOP in ${1} $(date): files consistent; pace/EXP1b_submit.sh main resumes ==="
    exit 0
  fi
  return "${rc}"
}
case "${STAGE}" in
  smoke) score smoke ;;
  main)
    score practice      # writes gates/<model>.json atomically, then practice/DONE.json
    [[ -f "${ROOT}/scores/${MODEL}/practice/DONE.json" ]] || { echo "no practice DONE.json after practice: refused"; exit 2; }
    score evaluation ;; # always scored once the gates file exists; the analysis reads the gates
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== EXP1b ${STAGE} ${MODEL} END $(date) ==="
