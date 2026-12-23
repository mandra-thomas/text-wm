#!/bin/bash
#SBATCH --job-name=CSA-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/CSA_gpu_%j.out
#SBATCH --error=logs/CSA_gpu_%j.err
#
# CSA (notes/research/paperA_cpu/designs/CSA_competing_sources.md): ONE model per job, submitted by
# pace/CSA_submit.sh only (it sets the partition, the one-type GPU constraint, --exclude, --time, --mem and the
# environment). No cluster path is written here; every path comes from the environment:
#   CSA_ROOT       study folder (scores/<model>/, scores/status/, weights/, logs/, jobs.txt)
#   CSA_CODE       the checkout, clean, HEAD at a CSA tag (smoke: smoke, params or deviation tag; main: params or
#                  deviation tag, with a design-frozen and a params tag among its ancestors)
#   CSA_SERVE_ENV  python environment with the pinned stack (torch 2.14.1+cu126, transformers 5.23.0)
#   CSA_HF_CACHE   shared Hugging Face cache (roster weights = "shared")
#   CSA_MODEL      roster tag; CSA_EXPECT_GPU  L40S | H100; CSA_STAGE  smoke | main
# smoke: tokenization gate GT (refusing), the two smoke dev families with G3 and timing -> scores/<model>/smoke/.
# main:  GT again, the 64 dev families, gates.json (atomic) before any confirmatory prompt, then the 256
#        confirmatory families -> scores/<model>/conf/DONE.json. Confirmatory prompts are scored whatever the gates
#        say; the analysis reads the gates.
# SIGUSR1 (five minutes before the limit: one Gemma family can take most of two) and SIGTERM are passed to the scorer,
# which stops between families with exit 3; the files are then consistent and `pace/CSA_submit.sh <stage> <model>`
# resumes from the saved families. A clean stop (EXP1b/ADR convention: the job exits 0, so Slurm shows COMPLETED)
# leaves the marker ${CSA_ROOT}/logs/chain/<job id>.clean_stop and sets the job's Slurm comment to "CSA clean stop
# (resumable)"; a finished stage has scores/<model>/conf/DONE.json (main) or smoke/smoke.json (smoke). Watchers read
# those files, never the job state alone.
set -euo pipefail
ROOT="${CSA_ROOT:?}"; CODE="${CSA_CODE:?}"; MODEL="${CSA_MODEL:?}"; STAGE="${CSA_STAGE:?}"
EXPECT="${CSA_EXPECT_GPU:?}"; SERVE="${CSA_SERVE_ENV:?}"; SHARED_CACHE="${CSA_HF_CACHE:?}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/CSA_parameters.md"
TAGP='research-CSA-competing-sources'
cd "${CODE}"
case "${STAGE}" in
  smoke) TAGRE="^${TAGP}-(smoke|params|deviation)-" ;;
  main)  TAGRE="^${TAGP}-(params|deviation)-" ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at a CSA tag for stage ${STAGE}: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
if [[ "${STAGE}" == main ]]; then
  for kind in design-frozen params; do
    ok=0
    for t in $(git tag -l "${TAGP}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
    [[ "${ok}" == 1 ]] || { echo "no CSA ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
  done
fi
git ls-files --error-unmatch "${PARAMS}" >/dev/null 2>&1 || { echo "the addendum is not committed: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
unset WF_CSA_TEST
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.csa.params check "${PARAMS}" >/dev/null
mkdir -p "${ROOT}/scores" "${ROOT}/weights" "${ROOT}/logs/chain"

# memory check, before any weight is loaded: host memory of the job >= roster mem_gb, GPU memory >= roster
# gpu_min_gb (decimal GB, as the cards are sold: an H100 80GB reports 81559 MiB, which is 85.5 GB but below 80 GiB)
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
forward() {  # $1 = signal: passed to the running scorer, which stops between families (exit 3)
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
  LOCAL="${TMPDIR:-/tmp}/csa_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== CSA ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
rc=0
run_bg python -m wf.research.csa.score --model "${MODEL}" --root "${ROOT}/scores" --params "${PARAMS}" \
  --expect-gpu "${EXPECT}" --stage "${STAGE}" || rc=$?
if (( rc == 3 )); then
  echo "=== CLEAN STOP in ${STAGE} $(date): files consistent; pace/CSA_submit.sh ${STAGE} ${MODEL} resumes ==="
  echo "$(date '+%F %T') stage=${STAGE} model=${MODEL}" > "${ROOT}/logs/chain/${SLURM_JOB_ID:-local}.clean_stop"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    scontrol update JobId="${SLURM_JOB_ID}" Comment="CSA clean stop (resumable)" 2>/dev/null || true
  fi
  exit 0
fi
(( rc == 0 )) || exit "${rc}"
if [[ "${STAGE}" == main ]]; then
  [[ -f "${ROOT}/scores/${MODEL}/gates.json" && -f "${ROOT}/scores/${MODEL}/conf/DONE.json" ]] \
    || { echo "no gates.json or conf/DONE.json after main: refused"; exit 2; }
else
  [[ -f "${ROOT}/scores/${MODEL}/smoke/smoke.json" ]] || { echo "no smoke.json after smoke: refused"; exit 2; }
fi
echo "=== CSA ${STAGE} ${MODEL} END $(date) ==="
