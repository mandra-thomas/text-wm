#!/bin/bash
#SBATCH --job-name=TJF-agent
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0,atl1-1-02-003-31-0
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/TJF_agent_%j.out
#SBATCH --error=logs/TJF_agent_%j.err
#
# TJF agent pilot jobs (design note Appendix A; wf.research.tjf.agent play): ONE agent per job, submitted by
# pace/TJF_submit.sh only. vLLM serves the agent (VLLM_MODEL = roster hf_id, VLLM_REVISION = roster revision,
# VLLM_EXTRA_ARGS = params.AGENT_VLLM_ARGS, i.e. bf16) next to the ALFWorld server (pace/_common.sh, the AH_job route).
# Environment as pace/TJF_gpu.sbatch, plus TJF_GAMES (JSON list of the 150 pilot game ids); TJF_STAGE is agent-smoke
# (first params.PILOT_SMOKE_GAMES games -> TJF_ROOT/agents/smoke) or agent-pilot (all -> TJF_ROOT/agents/pilot).
# Before vLLM starts: provenance, exact device name (nvidia-smi), host and GPU memory.
# play exit codes and what this job does with them:
#   0 all episodes saved -> done
#   5 params.AGENT_EPISODES_PER_SERVER new episodes played -> restart the ALFWorld server (it leaks memory per reset),
#     reset the harness-error count, resume
#   6 harness error (logged in errors.jsonl) -> check vLLM (restart it if it is down), restart the ALFWorld server,
#     retry the same episode; after params.AGENT_HARNESS_GIVE_UP errors in a row the job stops (exit 6)
#   3 clean stop (SIGUSR1 two minutes before the limit, or SIGTERM): the chain marker logs/chain/<job>.clean_stop is
#     written only after SIGUSR1 with no SIGTERM (time limit); a chained continuation resumes
#   4 refused (device): exit 4
set -euo pipefail
ROOT="${TJF_ROOT:?}"; CODE="${TJF_CODE:?}"; MODEL="${TJF_MODEL:?}"; STAGE="${TJF_STAGE:?}"
EXPECT="${TJF_EXPECT_GPU:?}"; SERVE="${TJF_SERVE_ENV:?}"; SHARED_CACHE="${TJF_HF_CACHE:?}"; GAMES="${TJF_GAMES:?}"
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
case "${STAGE}" in
  agent-smoke) SET=smoke; NARG=(--n "$(pyc -c 'from wf.research.tjf import params as PR; print(PR.PILOT_SMOKE_GAMES)')") ;;
  agent-pilot) SET=pilot; NARG=() ;;
  *) echo "unknown agent stage ${STAGE}"; exit 2 ;;
esac
OUT="${ROOT}/agents/${SET}"
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
activate_serve
python -c 'import torch, transformers, vllm; print("stack", torch.__version__, transformers.__version__, "vllm", vllm.__version__)'
mkdir -p "${OUT}" "${ROOT}/weights" "${ROOT}/logs/chain"

# continuation job (agent-pilot only): exit before vLLM starts unless the predecessor stopped cleanly
if [[ -n "${TJF_PREV_JOB:-}" ]]; then
  [[ "${STAGE}" == agent-pilot ]] || { echo "a continuation is for the agent pilot only: refused"; exit 2; }
  if python - "${OUT}/${MODEL}/episodes.jsonl" "$(python -c 'from wf.research.tjf import params as PR; print(PR.PILOT_N_GAMES * len(PR.VARIANTS))')" <<'PY'
import sys
from pathlib import Path
from wf.research.tjf.agent import read_episodes
p = Path(sys.argv[1])
sys.exit(0 if p.exists() and len({e["key"] for e in read_episodes(p)}) >= int(sys.argv[2]) else 1)
PY
  then echo "=== continuation: ${MODEL} pilot complete; nothing to do ==="; exit 0; fi
  if [[ ! -f "${ROOT}/logs/chain/${TJF_PREV_JOB}.clean_stop" ]]; then
    echo "=== continuation: predecessor ${TJF_PREV_JOB} did not end in a clean stop; the chain stops here (read its log) ==="
    exit 2
  fi
  echo "=== continuation of ${TJF_PREV_JOB}: resuming ${MODEL} ==="
fi

# exact device name (before vLLM), host and GPU memory
read -r _ _ MEM_GB GPU_MIN_GB _ _ PDEV < <(python -m wf.research.tjf.params slurm "${MODEL}")
[[ "${PDEV}" == "${EXPECT}" ]] || { echo "TJF_EXPECT_GPU '${EXPECT}' is not the parameters' '${PDEV}': refused"; exit 2; }
gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^ *//; s/ *$//')
[[ "${gname}" == "${EXPECT}" ]] || { echo "device '${gname}' is not '${EXPECT}': refused"; exit 2; }
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then have_mb="${SLURM_MEM_PER_NODE}"
else have_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo); fi
(( have_mb >= MEM_GB * 1024 )) || { echo "host memory ${have_mb} MB < ${MEM_GB} GB: refused"; exit 2; }
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
awk -v g="${gpu_mib}" -v n="${GPU_MIN_GB}" 'BEGIN{exit !(g * 1048576 >= n * 1e9)}' \
  || { echo "GPU memory ${gpu_mib} MiB < ${GPU_MIN_GB} GB: refused"; exit 2; }
read -r HF_ID REVISION WEIGHTS < <(python -c 'import sys; from wf.research.ls.models import ROSTER as R; s=R[sys.argv[1]]; print(s.hf_id, s.revision, s.weights)' "${MODEL}")
PER_SERVER=$(python -c 'from wf.research.tjf import params as PR; print(PR.AGENT_EPISODES_PER_SERVER)')
GIVE_UP=$(python -c 'from wf.research.tjf import params as PR; print(PR.AGENT_HARNESS_GIVE_UP)')

LOCAL=""
CHILD=""
GOT_USR1=0; GOT_TERM=0
cleanup() {
  stop_vllm || true; stop_alfworld_server || true
  if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""
}
forward() {
  [[ "$1" == USR1 ]] && GOT_USR1=1
  [[ "$1" == TERM ]] && GOT_TERM=1
  echo "=== signal $1 $(date): passed to the child ==="
  [[ -n "${CHILD}" ]] && kill -s "$1" "${CHILD}" 2>/dev/null || true
}
run_bg() {
  "$@" &
  CHILD=$!
  local rc
  while true; do
    rc=0; wait "${CHILD}" || rc=$?
    kill -0 "${CHILD}" 2>/dev/null || break
  done
  if (( rc > 128 )); then rc=0; wait "${CHILD}" 2>/dev/null || rc=$?; fi
  CHILD=""
  return "${rc}"
}
trap cleanup EXIT
trap 'forward TERM' TERM
trap 'forward USR1' USR1
if [[ "${WEIGHTS}" == "local" ]]; then
  LOCAL="${TMPDIR:-/tmp}/tjf_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: download ${MODEL} into node-local storage $(date) ==="
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${ROOT}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  echo "=== weights verified $(date) ==="
  export HF_HUB_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== TJF ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
export VLLM_MODEL="${HF_ID}" VLLM_REVISION="${REVISION}"
VLLM_EXTRA_ARGS="$(python -c 'from wf.research.tjf import params as PR; print(PR.AGENT_VLLM_ARGS)')"
export VLLM_EXTRA_ARGS
start_vllm
rc=0; errs=0
while true; do
  if (( GOT_USR1 || GOT_TERM )); then rc=3; break; fi
  start_alfworld_server
  rc=0
  run_bg python -m wf.research.tjf.agent play --agent "${MODEL}" --games "${GAMES}" --out "${OUT}" \
    --expect-gpu "${EXPECT}" --max-new-games "${PER_SERVER}" ${NARG[@]+"${NARG[@]}"} || rc=$?
  stop_alfworld_server || true
  if (( rc == 5 )); then errs=0; continue; fi
  if (( rc == 6 )); then
    errs=$((errs + 1))
    if (( errs >= GIVE_UP )); then echo "=== ${errs} harness errors in a row: giving up (see errors.jsonl) ==="; break; fi
    ensure_vllm || { stop_vllm || true; start_vllm; }
    continue
  fi
  break
done
if (( rc == 3 )); then
  if [[ -n "${SLURM_JOB_ID:-}" && "${GOT_USR1}" == 1 && "${GOT_TERM}" == 0 ]]; then
    echo "=== CLEAN STOP $(date) at the time limit: episodes saved; a chained continuation (or pace/TJF_submit.sh ${STAGE} ${MODEL}) resumes ==="
    date '+%F %T' > "${ROOT}/logs/chain/${SLURM_JOB_ID}.clean_stop"
  else
    echo "=== STOPPED $(date) by a cancel or termination signal: episodes saved; the chain stops here ==="
  fi
  exit 0
fi
(( rc == 4 )) && { echo "=== REFUSED $(date): device check of the agent ==="; exit 4; }
(( rc == 0 )) || { echo "=== ERROR $(date): play exit ${rc} ==="; exit "${rc}"; }
echo "=== TJF ${STAGE} ${MODEL} END $(date) ==="
