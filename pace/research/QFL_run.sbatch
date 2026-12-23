#!/bin/bash
#SBATCH --job-name=QFL
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0
#SBATCH --signal=B:USR1@1200
#
# QFL (notes/research/paperA_cpu/designs/QFL_question_free_closed_loop.md; clarifications 8-15 in
# QFL_implementation_clarifications.md). ONE model and ONE stage per job, submitted by pace/research/QFL_submit.sh only
# (it sets partition, constraint, --exclude, --time, --mem, --output and the environment). Paths come from the env:
#   QFL_BASE  run folder (card/, calib/, qfl_qual/, qfl_dev/, qfl_devsmoke/, qfl_load/, qfl_conf/, gates/, status/,
#             weights/, logs/)
#   QFL_CODE  the frozen checkout, clean, HEAD at a research-QFL-implementation-* or -deviation-* tag
#   QFL_SERVE_ENV (pinned stack torch 2.14.1+cu126, transformers 5.23.0), QFL_HF_CACHE (shared weights)
#   QFL_MODEL, QFL_STAGE (qual | dev | conf), QFL_SHARD (conf), QFL_CONF_TIME_S (dev: walltime of the conf jobs)
#   QFL_G1_OUTCOME (Qwen3.5-9B: archived B1 gate.json), QFL_B1_QUAL_DIR (Qwen3.5-9B: archived B1 outcome_qual folder)
#   QFL_PREV_JOB  set on a continuation job: the job it is chained on (afterany)
# Signal margin: SIGUSR1 20 minutes before the limit. The stage stops only between episodes (qualification: between
# states); one confirmatory episode at the q90 planning load (1,421 queries) takes up to about 3 min on Qwen3.5-9B and
# several times that on Gemma, so 1200 s is more than twice the slowest model's q90 episode.
# Exit codes of the Python stage: 0 done, 3 clean stop (SIGUSR1 at the margin or SIGTERM, passed to
# it; a chain marker logs/chain/<job>.clean_stop only for USR1 without TERM), 4 calibration incomplete / G4,
# 5 G0, 6 card mismatch, 7 prefix cache, 2 other refusal. Status markers are written by the Python stage.
set -euo pipefail
BASE="${QFL_BASE:?}"; CODE="${QFL_CODE:?}"; MODEL="${QFL_MODEL:?}"; STAGE="${QFL_STAGE:?}"
SERVE="${QFL_SERVE_ENV:?}"; SHARED_CACHE="${QFL_HF_CACHE:?}"
cd "${CODE}"
git tag --points-at HEAD | grep -qE '^research-QFL-(implementation|deviation)-' \
  || { echo "HEAD is not at a QFL implementation or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
git merge-base --is-ancestor research-QFL-design-frozen-2026-12-23 HEAD \
  || { echo "the QFL design tag is not an ancestor of HEAD: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
unset WF_MOCK_SCORE QFL_MOCK_DEVICE
activate_serve
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
mkdir -p "${BASE}/weights" "${BASE}/logs/chain"

if [[ -n "${QFL_PREV_JOB:-}" ]]; then   # continuation: exit before any download unless the predecessor stopped cleanly
  if [[ -f "${BASE}/status/${MODEL}.json" ]]; then echo "=== continuation: ${MODEL} has a status marker; nothing to do ==="; exit 0; fi
  case "${STAGE}" in
    qual) [[ -f "${BASE}/calib/${MODEL}/qfl_thresholds_outcome.json" ]] && { echo "=== continuation: qualification done ==="; exit 0; } ;;
    dev)  [[ -f "${BASE}/qfl_conf/${MODEL}/run_meta.json" ]] && { echo "=== continuation: development stage done ==="; exit 0; } ;;
    conf) # exit only if this shard is done and either another shard is still open (its last job finishes the run)
          # or the finishing records (DONE.json, selfreplay.json, rescore.json) all exist
          if [[ -f "${BASE}/qfl_conf/${MODEL}/complete_shard${QFL_SHARD:?}.json" ]]; then
            if python3 -c 'import json,sys; from pathlib import Path; d=Path(sys.argv[1]); S=int(json.loads((d/"run_meta.json").read_text())["shard_plan"]["n_shards"]); a=all((d/f"complete_shard{k}.json").exists() for k in range(S)); f=all((d/n).exists() for n in ("DONE.json","selfreplay.json","rescore.json")); sys.exit(0 if (not a or f) else 1)' "${BASE}/qfl_conf/${MODEL}"; then
              echo "=== continuation: shard done (the job finishing the last shard writes DONE.json) ==="; exit 0
            fi
            echo "=== continuation: every shard complete, finishing records missing: this job finishes the run ==="
          fi ;;
  esac
  if [[ ! -f "${BASE}/logs/chain/${QFL_PREV_JOB}.clean_stop" ]]; then
    echo "=== continuation: predecessor ${QFL_PREV_JOB} did not end in a clean stop; the chain stops here ==="; exit 2
  fi
fi

# card: the observed GPU must be the card_choice.json device before anything is loaded (the Python stage asserts again)
WANT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["device"])' "${BASE}/card/${MODEL}/card_choice.json")"
GOT="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
[[ "${GOT}" == "${WANT}" ]] || { echo "GPU ${GOT} differs from card_choice.json ${WANT}: refused"; exit 6; }
read -r GPU_MIN_GB WEIGHTS < <(python -c 'import sys; from wf.research.ds.models import ROSTER as R; s=R[sys.argv[1]]; print(s.gpu_min_gb, s.weights)' "${MODEL}")
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
awk -v g="${gpu_mib}" -v n="${GPU_MIN_GB}" 'BEGIN{exit !(g * 1048576 >= n * 1e9)}' \
  || { echo "GPU memory ${gpu_mib} MiB < ${GPU_MIN_GB} GB: refused"; exit 2; }

LOCAL=""; CHILD=""; GOT_USR1=0; GOT_TERM=0
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
forward() {
  [[ "$1" == USR1 ]] && GOT_USR1=1
  [[ "$1" == TERM ]] && GOT_TERM=1
  echo "=== signal $1 $(date): passed to the stage ==="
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
  LOCAL="${TMPDIR:-/tmp}/qfl_hf_${SLURM_JOB_ID:-local}_${MODEL}"
  mkdir -p "${LOCAL}"
  run_bg env HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.natcons.weights --model "${MODEL}" \
    --cache "${LOCAL}" --out "${BASE}/weights/${MODEL}_${SLURM_JOB_ID:-local}.json"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}"
fi
export HF_HUB_OFFLINE=1

echo "=== QFL ${STAGE} ${MODEL} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
rc=0
case "${STAGE}" in
  qual) run_bg python -m wf.research.qfl.qual --base "${BASE}" --model "${MODEL}" || rc=$? ;;
  dev)  run_bg python -m wf.research.qfl.run dev --base "${BASE}" --model "${MODEL}" \
          --conf-walltime-s "${QFL_CONF_TIME_S:?}" ${QFL_G1_OUTCOME:+--g1-outcome "${QFL_G1_OUTCOME}"} \
          ${QFL_B1_QUAL_DIR:+--b1-qual-dir "${QFL_B1_QUAL_DIR}"} || rc=$? ;;
  conf) run_bg python -m wf.research.qfl.run conf --base "${BASE}" --model "${MODEL}" --shard "${QFL_SHARD:?}" || rc=$? ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
if (( rc == 3 )); then
  if [[ -n "${SLURM_JOB_ID:-}" && "${GOT_USR1}" == 1 && "${GOT_TERM}" == 0 ]]; then
    date '+%F %T' > "${BASE}/logs/chain/${SLURM_JOB_ID}.clean_stop"
    echo "=== CLEAN STOP at the time limit $(date): a chained continuation resumes ==="
  else
    echo "=== STOPPED by a cancel or termination $(date): the chain stops; resume with QFL_submit.sh ==="
  fi
  exit 0
fi
echo "=== QFL ${STAGE} ${MODEL} END $(date) rc=${rc} ==="
if (( rc == 0 )) && [[ "${STAGE}" == dev && -f "${BASE}/qfl_conf/${MODEL}/run_meta.json" && "${QFL_AUTO_CONF:-1}" == 1 ]]; then
  bash "${CODE}/pace/research/QFL_submit.sh" conf "${MODEL}"   # admitted: submit the confirmatory shards now
fi
exit "${rc}"
