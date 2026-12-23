#!/bin/bash
#SBATCH --job-name=ADR-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/ADR_gpu_%j.out
#SBATCH --error=logs/ADR_gpu_%j.err
#
# ADR (notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md): ONE model per job, submitted by
# pace/ADR_submit.sh only (it sets the partition, the one-type GPU constraint, --exclude, --time, --mem and the
# environment; the --exclude directive above is the same default list of the two nodes with uncorrectable ECC errors).
# No cluster path is written here; every path comes from the environment:
#   ADR_ROOT        study folder (scores/<model>/, scores/status/, tokcheck/, weights/, logs/)
#   ADR_CODE        the frozen checkout, clean, HEAD at an ADR params or deviation tag
#   ADR_SERVE_ENV   python environment with the pinned stack (torch 2.14.1+cu126, transformers 5.23.0)
#   ADR_HF_CACHE    shared Hugging Face cache (roster weights = "shared")
#   ADR_MODEL       roster tag; ADR_EXPECT_GPU  L40S | H100; ADR_STAGE  smoke | main
#   ADR_PREV_JOB    set (by ADR_submit.sh) on a continuation job: the job it is chained on (afterany)
# smoke: G-TOK (refusing) and every cell of the 2 smoke families -> scores/<model>/smoke/smoke.json (shapes, timing).
# main:  dev gate pilot (G-TOK on every dev prompt), prompt audit, gates.json (written atomically from the dev files
#        before any goal prompt), then the confirmatory families only if admitted -> conf/DONE.json.
# Scorer exit codes: 0 done, 3 clean stop (SIGUSR1 two minutes before the limit, or SIGTERM, passed to the scorer, which
# stops between families; the chain marker is written only after SIGUSR1 with no SIGTERM, i.e. at the time limit, so
# a chained continuation resumes; after a cancel or preemption the chain stops and `pace/ADR_submit.sh main <model>`
# resumes by hand; to stop a model, cancel all of its chain's job ids in one scancel call), 4 refused (G-TOK: the status marker
# "not assessable (refused: tokenization)" is written), 1 any other refusal (for example a template or token-id
# mismatch: the job stops and NO status marker is written).
set -euo pipefail
ROOT="${ADR_ROOT:?}"; CODE="${ADR_CODE:?}"; MODEL="${ADR_MODEL:?}"; STAGE="${ADR_STAGE:?}"
EXPECT="${ADR_EXPECT_GPU:?}"; SERVE="${ADR_SERVE_ENV:?}"; SHARED_CACHE="${ADR_HF_CACHE:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/ADR_parameters.md"
TAGPFX="research-ADR-action-dependent-relevance"
cd "${CODE}"
git tag --points-at HEAD | grep -qE "^${TAGPFX}-(params|deviation)-" \
  || { echo "HEAD is not at an ADR params or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
for kind in design-frozen params; do
  ok=0
  for t in $(git tag -l "${TAGPFX}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
  [[ "${ok}" == 1 ]] || { echo "no ADR ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
done
git ls-files --error-unmatch "${PARAMS}" >/dev/null 2>&1 || { echo "the addendum is not committed: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
unset WF_ADR_TEST WF_ADR_MOCK_READER WF_ADR_MOCK_STOP_AFTER WF_ADR_MOCK_MERGE_NEWLINE
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.adr.params check "${PARAMS}" >/dev/null
mkdir -p "${ROOT}/scores" "${ROOT}/weights" "${ROOT}/logs/chain"

# continuation job (main only): exit before any weight download unless the predecessor stopped cleanly
if [[ -n "${ADR_PREV_JOB:-}" ]]; then
  [[ "${STAGE}" == main ]] || { echo "a continuation is for the main stage only: refused"; exit 2; }
  M="${ROOT}/scores/${MODEL}"
  if [[ -f "${M}/conf/DONE.json" ]]; then echo "=== continuation: ${MODEL} confirmatory done; nothing to do ==="; exit 0; fi
  if [[ -f "${ROOT}/scores/status/${MODEL}.json" ]]; then echo "=== continuation: ${MODEL} has a status marker; nothing to do ==="; exit 0; fi
  if [[ -f "${M}/gates.json" ]] && ! python -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["gates"]["admitted"] else 1)' "${M}/gates.json"; then
    echo "=== continuation: ${MODEL} not admitted on dev; nothing to do ==="; exit 0
  fi
  if [[ ! -f "${ROOT}/logs/chain/${ADR_PREV_JOB}.clean_stop" ]]; then
    echo "=== continuation: predecessor ${ADR_PREV_JOB} did not end in a clean stop; the chain stops here (read its log) ==="
    exit 2
  fi
  echo "=== continuation of ${ADR_PREV_JOB}: resuming ${MODEL} ==="
fi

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
GOT_USR1=0; GOT_TERM=0   # signals received: a chain marker only for USR1 (time limit) without TERM (cancel)
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
forward() {  # $1 = signal: passed to the running scorer, which stops between families (exit 3)
  [[ "$1" == USR1 ]] && GOT_USR1=1
  [[ "$1" == TERM ]] && GOT_TERM=1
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
  LOCAL="${TMPDIR:-/tmp}/adr_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== ADR ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
score() {  # $1 = scorer stage; returns 0 (stage done); exits on a clean stop (0) or a refusal (4)
  local rc=0
  run_bg python -m wf.research.adr.score --model "${MODEL}" --root "${ROOT}/scores" --params "${PARAMS}" \
    --expect-gpu "${EXPECT}" --stage "$1" || rc=$?
  if (( rc == 3 )); then
    if [[ -n "${SLURM_JOB_ID:-}" && "${GOT_USR1}" == 1 && "${GOT_TERM}" == 0 ]]; then
      echo "=== CLEAN STOP in ${1} $(date) at the time limit: files consistent; a chained continuation (or pace/ADR_submit.sh main ${MODEL}) resumes ==="
      date '+%F %T' > "${ROOT}/logs/chain/${SLURM_JOB_ID}.clean_stop"
    else
      echo "=== STOPPED in ${1} $(date) by a cancel or termination signal (SIGTERM): files consistent; the chain stops here; resume with pace/ADR_submit.sh main ${MODEL} ==="
    fi
    exit 0
  fi
  if (( rc == 4 )); then
    echo "=== REFUSED in ${1} $(date): ${MODEL} is not assessable (refused: tokenization); marker present ==="
    exit 4
  fi
  return "${rc}"
}
case "${STAGE}" in
  smoke)
    score smoke
    [[ -f "${ROOT}/scores/${MODEL}/smoke/smoke.json" ]] || { echo "no smoke.json after smoke: refused"; exit 2; } ;;
  main)
    score main        # dev, audit, gates (gates.json before any goal prompt), conf only if admitted
    [[ -f "${ROOT}/scores/${MODEL}/dev/DONE.json" && -f "${ROOT}/scores/${MODEL}/gates.json" ]] \
      || { echo "no dev DONE.json or gates.json after main: refused"; exit 2; }
    if python -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["gates"]["admitted"] else 1)' \
         "${ROOT}/scores/${MODEL}/gates.json"; then
      [[ -f "${ROOT}/scores/${MODEL}/conf/DONE.json" ]] || { echo "admitted but no conf DONE.json: refused"; exit 2; }
    else
      echo "=== ${MODEL} not admitted on dev: confirmatory not scored ==="
    fi ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== ADR ${STAGE} ${MODEL} END $(date) ==="
