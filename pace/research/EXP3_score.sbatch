#!/bin/bash
#SBATCH --job-name=EXP3-score
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --export=ALL
# One model, one stage (smoke | 1 | 2), one shard. Submitted by EXP3_submit.sh, which sets the partition, GPU
# constraint, time limit and the log paths (-o/-e under ${EXP3_BASE}/logs) on the sbatch command line.
# Inputs (environment): EXP3_CODE_HINT (exec checkout), EXP3_MODEL, EXP3_STAGE, EXP3_SHARD (i/n),
#   EXP3_STORED (stored yes/no run dir, Stage 1 shard 0 only), optional EXP3_CONDS (Stage 2 subset),
#   EXP3_LIMIT_S, EXP3_MARGIN (s), EXP3_RESUBMIT_LEFT (default 3).
# Exit codes are exp3_score's: 0 done (writes DONE marker), 3 clean time-limit stop (resubmits itself while
# EXP3_RESUBMIT_LEFT > 0), 2/5/6/7 refusals and G0 failures (never resubmitted; read the log).
source "${EXP3_CODE_HINT:?}/pace/research/EXP3_env.sh"
START=$(date +%s)
# The earlier of Slurm's end time (if the batch environment sets it) and START + EXP3_LIMIT_S, which EXP3_submit.sh
# derives from the same -t value it submits with (review m2).
END=$(( START + ${EXP3_LIMIT_S:?EXP3_LIMIT_S is set by EXP3_submit.sh from EXP3_TIME} ))
if [[ -n "${SLURM_JOB_END_TIME:-}" && "${SLURM_JOB_END_TIME}" -lt "${END}" ]]; then END="${SLURM_JOB_END_TIME}"; fi
STOP=$(( END - ${EXP3_MARGIN:-300} ))
MODEL="${EXP3_MODEL:?}" STAGE="${EXP3_STAGE:?}" SHARD="${EXP3_SHARD:-0/1}"
OUT="${EXP3_RUNDIR}/${MODEL}"
mkdir -p "${OUT}"
echo "=== EXP3 START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=${EXP3_TAG} model=${MODEL} stage=${STAGE} shard=${SHARD}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
"${EXP3_PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
# Big models are read from node-local storage.
WEIGHTS_MODE="$("${EXP3_PY}" -c 'import sys; from wf.research.ds.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${MODEL}")"
if [[ "${WEIGHTS_MODE}" == "local" ]]; then
  LOCAL="${TMPDIR:-/tmp}/exp3_hf_${SLURM_JOB_ID:-x}_${MODEL}"
  mkdir -p "${LOCAL}"
  HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${EXP3_PY}" -m wf.research.natcons.weights \
    --model "${MODEL}" --cache "${LOCAL}" --out "${EXP3_BASE}/weights/${MODEL}_${SLURM_JOB_ID:-x}.json"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}" HF_HUB_OFFLINE=1
fi

ARGS=(--params "${EXP3_PARAMS}" --model "${MODEL}" --stage "${STAGE}" --out "${OUT}" --shard "${SHARD}"
      --items "${EXP3_CODE}/data/ds_pa/withlist_fresh_v1.jsonl.gz" --stop-epoch "${STOP}")
if [[ "${STAGE}" == "1" && "${SHARD%%/*}" == "0" ]]; then ARGS+=(--bridge-stored "${EXP3_STORED:?Stage 1 shard 0 needs EXP3_STORED}"); fi
if [[ -n "${EXP3_CONDS:-}" ]]; then ARGS+=(--conds "${EXP3_CONDS}"); fi
set +e
"${EXP3_PY}" -m wf.research.ds_pa.exp3_score "${ARGS[@]}"
rc=$?
set -e
echo "=== EXP3 rc=${rc} $(date) elapsed $(( $(date +%s) - START ))s"
TAGF="${OUT}/DONE_${STAGE}_shard${SHARD%%/*}of${SHARD##*/}${EXP3_CONDS:+_${EXP3_CONDS//,/+}}"
if (( rc == 0 )); then
  date "+%FT%T%z" > "${TAGF}.tmp.$$" && mv -f "${TAGF}.tmp.$$" "${TAGF}"
elif (( rc == 3 )); then
  left=$(( ${EXP3_RESUBMIT_LEFT:-3} - 1 ))
  if (( left >= 0 )); then
    echo "=== time-limit stop: resubmitting (left ${left})"
    EXP3_RESUBMIT_LEFT=${left} sbatch --export=ALL ${EXP3_SBATCH_ARGS:-} "${EXP3_CODE}/pace/research/EXP3_score.sbatch"
  else
    echo "=== time-limit stop and no resubmissions left: resume by hand (EXP3_submit.sh)"
  fi
fi
cleanup
exit "${rc}"
