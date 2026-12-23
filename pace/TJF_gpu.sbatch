#!/bin/bash
#SBATCH --job-name=TJF-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0,atl1-1-02-003-31-0
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/TJF_gpu_%j.out
#SBATCH --error=logs/TJF_gpu_%j.err
#
# TJF judge jobs (wf.research.tjf.run): ONE model per job, submitted by pace/TJF_submit.sh only (it sets the partition,
# the one-card constraint, --exclude, --time, --mem, the comment and the environment; the --exclude directive above is
# the same list as params.EXCLUDE_NODES). No cluster path is written here; every path comes from the environment:
#   TJF_ROOT        study folder (scores/<model>/, scores/status/, weights/, logs/)
#   TJF_CODE        the frozen checkout, clean, HEAD at a TJF params or deviation tag (design-frozen + params ancestors)
#   TJF_SERVE_ENV   python environment with the pinned stack params.STACK_PIN
#   TJF_HF_CACHE    shared Hugging Face cache (roster weights = "shared")
#   TJF_DATA        part 1's trajectories_<pop>.jsonl.gz folder
#   TJF_MODEL       judge tag; TJF_STAGE smoke | main | audit; TJF_EXPECT_GPU the exact device name of params
#   TJF_POP, TJF_PRES  population (A|B) and presentations; TJF_DEVIATION_ID  set only for the 5.2 bf16 fallback
#   TJF_PREV_JOB    set (by TJF_submit.sh) on a continuation job: the job it is chained on (afterany)
# Before any weight: provenance, stack pin, exact device name (nvidia-smi), host and GPU memory. The scorer repeats
# the device check (I12) with --expect-gpu.
# Scorer exit codes: 0 done, 2 error (no marker), 3 clean stop (SIGUSR1 two minutes before the limit, or SIGTERM,
# passed to the scorer, which stops between trajectories; the chain marker logs/chain/<job>.clean_stop is written only
# after SIGUSR1 with no SIGTERM, i.e. at the time limit, so a chained continuation resumes; after a cancel the chain
# stops and `pace/TJF_submit.sh main <model>` resumes by hand), 4 refused (tokenization writes a status marker; I12,
# precision and the I5 memory failure write none).
set -euo pipefail
ROOT="${TJF_ROOT:?}"; CODE="${TJF_CODE:?}"; MODEL="${TJF_MODEL:?}"; STAGE="${TJF_STAGE:?}"
EXPECT="${TJF_EXPECT_GPU:?}"; SERVE="${TJF_SERVE_ENV:?}"; SHARED_CACHE="${TJF_HF_CACHE:?}"; DATA="${TJF_DATA:?}"
POP="${TJF_POP:-A}"; PRES="${TJF_PRES:-event,full}"; DEV="${TJF_DEVIATION_ID:-}"
cd "${CODE}"
PY="${SERVE}/bin/python"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }
TAGRE="$(pyc -c 'from wf.research.tjf import params as PR; print(PR.RUN_TAG_RE)')"
TAGPFX="$(pyc -c 'from wf.research.tjf import params as PR; print(PR.TAG_PREFIX)')"
git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at a TJF params or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
for kind in design-frozen params; do
  ok=0
  for t in $(git tag -l "${TAGPFX}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
  [[ "${ok}" == 1 ]] || { echo "no TJF ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
done
PREC=fp32; FALLBACK=()
if [[ -n "${DEV}" ]]; then PREC=bf16; FALLBACK=(--bf16-fallback --deviation-id "${DEV}"); fi
[[ "${STAGE}" == audit ]] && PREC=bf16
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
activate_serve
python -c 'import torch, transformers; from wf.research.tjf import params as PR; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == PR.STACK_PIN, v'
mkdir -p "${ROOT}/scores" "${ROOT}/weights" "${ROOT}/logs/chain"
M="${ROOT}/scores/${MODEL}"

# continuation job (main only): exit before any weight download unless the predecessor stopped cleanly
if [[ -n "${TJF_PREV_JOB:-}" ]]; then
  [[ "${STAGE}" == main ]] || { echo "a continuation is for the main stage only: refused"; exit 2; }
  if [[ -f "${M}/DONE_${POP}.json" ]]; then echo "=== continuation: ${MODEL} population ${POP} done; nothing to do ==="; exit 0; fi
  if python -c 'import sys; from pathlib import Path; from wf.research.tjf import params as PR; sys.exit(0 if PR.refused(Path(sys.argv[1]), sys.argv[2]) else 1)' "${ROOT}/scores" "${MODEL}"; then
    echo "=== continuation: ${MODEL} has a refusal marker; nothing to do ==="; exit 0
  fi
  if [[ ! -f "${ROOT}/logs/chain/${TJF_PREV_JOB}.clean_stop" ]]; then
    echo "=== continuation: predecessor ${TJF_PREV_JOB} did not end in a clean stop; the chain stops here (read its log) ==="
    exit 2
  fi
  echo "=== continuation of ${TJF_PREV_JOB}: resuming ${MODEL} ==="
fi

# exact device name (I12, before any weight), then host memory >= params mem_gb and GPU memory >= params gpu_min_gb
# (decimal GB, as cards are sold)
read -r _ _ MEM_GB GPU_MIN_GB _ _ PDEV < <(python -m wf.research.tjf.params slurm "${MODEL}")
[[ "${PDEV}" == "${EXPECT}" ]] || { echo "TJF_EXPECT_GPU '${EXPECT}' is not the parameters' '${PDEV}': refused"; exit 2; }
gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^ *//; s/ *$//')
[[ "${gname}" == "${EXPECT}" ]] || { echo "device '${gname}' is not '${EXPECT}': refused (I12)"; exit 2; }
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then have_mb="${SLURM_MEM_PER_NODE}"
else have_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo); fi
(( have_mb >= MEM_GB * 1024 )) || { echo "host memory ${have_mb} MB < ${MEM_GB} GB: refused"; exit 2; }
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
awk -v g="${gpu_mib}" -v n="${GPU_MIN_GB}" 'BEGIN{exit !(g * 1048576 >= n * 1e9)}' \
  || { echo "GPU memory ${gpu_mib} MiB < ${GPU_MIN_GB} GB: refused"; exit 2; }
WEIGHTS=$(python -c 'import sys; from wf.research.ls.models import ROSTER as R; print(R[sys.argv[1]].weights)' "${MODEL}")

LOCAL=""
CHILD=""
GOT_USR1=0; GOT_TERM=0   # signals received: a chain marker only for USR1 (time limit) without TERM (cancel)
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
forward() {  # $1 = signal: passed to the running child, which stops between units (exit 3)
  [[ "$1" == USR1 ]] && GOT_USR1=1
  [[ "$1" == TERM ]] && GOT_TERM=1
  echo "=== signal $1 $(date): passed to the child ==="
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
  LOCAL="${TMPDIR:-/tmp}/tjf_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== TJF ${STAGE} ${MODEL} pop=${POP} pres=${PRES} precision=${PREC} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
rc=0
run_bg python -m wf.research.tjf.run --model "${MODEL}" --stage "${STAGE}" --data "${DATA}" --root "${ROOT}/scores" \
  --expect-gpu "${EXPECT}" --pop "${POP}" --pres "${PRES}" --code "${CODE}" ${FALLBACK[@]+"${FALLBACK[@]}"} || rc=$?
if (( rc == 3 )); then
  if [[ -n "${SLURM_JOB_ID:-}" && "${GOT_USR1}" == 1 && "${GOT_TERM}" == 0 ]]; then
    echo "=== CLEAN STOP in ${STAGE} $(date) at the time limit: files consistent; a chained continuation (or pace/TJF_submit.sh main ${MODEL}) resumes ==="
    date '+%F %T' > "${ROOT}/logs/chain/${SLURM_JOB_ID}.clean_stop"
  else
    echo "=== STOPPED in ${STAGE} $(date) by a cancel or termination signal: files consistent; the chain stops here; resume with pace/TJF_submit.sh ${STAGE} ${MODEL} ==="
  fi
  exit 0
fi
if (( rc == 4 )); then echo "=== REFUSED in ${STAGE} $(date): ${MODEL} (see the scorer's message above and run_record.json) ==="; exit 4; fi
(( rc == 0 )) || { echo "=== ERROR in ${STAGE} $(date): scorer exit ${rc} ==="; exit "${rc}"; }
case "${STAGE}" in
  smoke) [[ -f "${M}/smoke/smoke_${PREC}.json" ]] || { echo "no smoke_${PREC}.json after smoke: refused"; exit 2; } ;;
  main)  [[ -f "${M}/DONE_${POP}.json" ]] || { echo "no DONE_${POP}.json after main: refused"; exit 2; } ;;
  audit) [[ -f "${ROOT}/scores/audit_model_${POP}.jsonl" ]] || { echo "no audit_model_${POP}.jsonl after audit"; exit 2; } ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== TJF ${STAGE} ${MODEL} END $(date) ==="
