#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
# HCX second job (notes/research/HCX_design.md, section 12): the swapped-task prompt for every admissible action at the
# 2,616 states that have a swap object, and the aware and blind prompts of the 620 archived single-candidate actions that
# never got an aware score. Separate job and tag; the main run is only read. The scorer is the main run's, unchanged
# (checked by checksum). It skips every score it already has if the prompt hash is equal, so the main run's COMPLETE
# score file is first copied into this job's folder as shard 90; a changed aware or blind prompt would stop the job. (If
# that file lacked rows, the scorer would compute them here too; the analysis reads the main scores from the main folder.)
# L40S only: the archived scores were reproduced to 1e-7 on L40S (655 candidates per model), while A40 and H200 give a
# median absolute difference of 0.125 nats, above the analysis gate's 0.05 (HCX_design.md, numerics).
# No score, no contrast and no score summary is printed: the log shows counts, seconds and exit codes only.
# Set at submission by HCX_submit.sh: HCX_CODE, HCX_MODEL, HCX_RUN, HCX_MAIN_DIR, HCX_LIMIT_S, HCX_MARGIN.
# Exit codes are the scorer's: 0 done, 3 partial (resume from the done markers), 2 refused, 5 G0 failure.
set -euo pipefail
CODE="${HCX_CODE:?}"
ROOT="${HCX_ROOT:-/storage/ice1/2/1/gmat3/research/HCX}"
cd "${CODE}"
[[ -f "${CODE}/.hcx_tag" ]] || { echo "no .hcx_tag in ${CODE}; not an exec dir"; exit 2; }
TAG=$(cat "${CODE}/.hcx_tag")
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "exec dir ${CODE} does not match its tag ${TAG}"; exit 2; }
sha256sum -c --quiet .hcx_manifest.sha256 || { echo "exec dir modified since preparation; refusing"; exit 2; }
sha256sum -c --quiet pace/research/HCX_scorer.sha256 || { echo "scorer differs from the smoke-tested commit; refusing"; exit 2; }
(cd data/hc && sha256sum -c --quiet admissible_states_swap_v1.jsonl.gz.sha256) || { echo "states checksum mismatch"; exit 2; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
[[ "${GPU}" == *L40S* ]] || { echo "GPU is '${GPU}', need an L40S (archive reproducibility); refusing"; exit 2; }
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV
PY="${HCX_PY:-/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python}"   # transformers 4.51.3, as in the smoke
START=$(date +%s)
# stop time: the job's real end if Slurm gives it, else start + requested limit; minus the margin
END="${SLURM_JOB_END_TIME:-$(( START + ${HCX_LIMIT_S:?} ))}"
STOP=$(( END - ${HCX_MARGIN:-300} ))
OUT="${ROOT}/runs/${TAG}/${HCX_RUN:?}/${HCX_MODEL:?}"
mkdir -p "${OUT}"
echo "=== hcx swapped ${HCX_MODEL} START $(date) host=$(hostname) gpu=${GPU} tag=${TAG} job=${SLURM_JOB_ID:-local}"
printf "%s %s\n" "${TAG}" "$(cat "${CODE}/.hcx_commit")" > "${OUT}/TAG"
echo "Scores are sealed until the analysis plan and code (HCX_design.md) are committed. Do not open scores_*.jsonl." \
    > "${ROOT}/runs/${TAG}/SEALED_UNTIL_ANALYSIS_COMMITTED"
SEED="${OUT}/scores_${HCX_MODEL}_shard90.jsonl"
if [[ ! -f "${SEED}" ]]; then
  MAIN="${HCX_MAIN_DIR:?}/${HCX_MODEL}"
  [[ -f "${MAIN}/COMPLETE" ]] || { echo "main run ${MAIN} is not COMPLETE; nothing scored"; exit 2; }
  cp "${MAIN}/scores_${HCX_MODEL}_shard00.jsonl" "${SEED}.tmp"; mv "${SEED}.tmp" "${SEED}"
fi
set +e
"${PY}" -m wf.research.natcons.score --model "${HCX_MODEL}" --out "${OUT}" \
    --states data/hc/admissible_states_swap_v1.jsonl.gz --pops withlist --subset stress+repro \
    --stop-epoch "${STOP}"
rc=$?
set -e
# atomic completion marker: written only when the scorer reports every state of the run done
if (( rc == 0 )); then
  tmp="${OUT}/.COMPLETE.tmp.$$"; date "+%FT%T%z" > "${tmp}"; mv -f "${tmp}" "${OUT}/COMPLETE"
fi
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
