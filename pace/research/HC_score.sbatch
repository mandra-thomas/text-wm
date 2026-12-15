#!/bin/bash
#SBATCH --job-name=hc-score
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
# Item C of notes/research/harm_causal_gpu_design.md: aware and blind yes/no scores of every admissible action at the
# with-list agent's 2,973 natural states (data/hc/admissible_states_v1.jsonl.gz), with natcons' scorer unchanged.
# HC_SUBSET=stress+repro (llama3.1-8b, mistral-7b-v0.3: prompts byte-identical to the archived Stage 1b yes/no scores):
# the new admissible actions everywhere, the archived natural candidates at natcons' seeded 10% sample as a
# reproducibility check. HC_SUBSET=all (qwen3-8b: natcons scores it in plain text with the observation readout, NOT the
# archived chat yes/no format, so every candidate is rescored and Qwen is compared only with itself). Set at submission
# by HC_submit.sh: HC_CODE (the immutable exec dir), HC_STAGE, HC_MODEL, HC_SUBSET, HC_RUN, HC_MAX_STATES (0 = all),
# HC_LIMIT_S, HC_MARGIN. Outputs go to runs/<tag>/<run>/<model>/ so no two tags ever share an output folder.
# Exit codes are the scorer's: 0 done, 3 partial (resume from the done markers), 2 refused, 5 G0 failure.
set -euo pipefail
CODE="${HC_CODE:?}"
ROOT=/storage/ice1/2/1/gmat3/research/HC
cd "${CODE}"
[[ -f "${CODE}/.hc_tag" ]] || { echo "no .hc_tag in ${CODE}; not an exec dir"; exit 2; }
TAG=$(cat "${CODE}/.hc_tag")
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "exec dir ${CODE} does not match its tag ${TAG}"; exit 2; }
(cd "${CODE}" && sha256sum -c --quiet .hc_manifest.sha256) || { echo "exec dir modified since preparation; refusing"; exit 2; }
(cd data/hc && sha256sum -c --quiet admissible_states_v1.jsonl.gz.sha256) || { echo "states checksum mismatch"; exit 2; }
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV
PY=/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python   # transformers 4.51.3 (the anchor models' environment)
START=$(date +%s)
echo "=== hc ${HC_STAGE:?} ${HC_MODEL:?} START $(date) host=$(hostname) tag=${TAG} job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
STOP=$(( START + ${HC_LIMIT_S:?} - ${HC_MARGIN:-300} ))
OUT="${ROOT}/runs/${TAG}/${HC_RUN:?}/${HC_MODEL}"
mkdir -p "${OUT}"
printf "%s %s\n" "${TAG}" "$(cat "${CODE}/.hc_commit")" > "${OUT}/TAG"
set +e
"${PY}" -m wf.research.natcons.score --model "${HC_MODEL}" --out "${OUT}" \
    --states data/hc/admissible_states_v1.jsonl.gz --pops withlist --subset "${HC_SUBSET:?}" \
    --max-states "${HC_MAX_STATES:-0}" --stop-epoch "${STOP}"
rc=$?
set -e
# atomic completion marker: written only when the scorer reports every state of the run done
if (( rc == 0 )); then
  tmp="${OUT}/.COMPLETE.tmp.$$"; date -Is > "${tmp}"; mv -f "${tmp}" "${OUT}/COMPLETE"
fi
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
