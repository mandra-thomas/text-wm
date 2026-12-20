# EXP3 (question-free feasibility readout) shared preamble for Slurm jobs.
# Cluster paths come ONLY from the environment (public repository: no usernames or personal paths here):
#   EXP3_BASE  run root on cluster storage (runs/, logs/, weights/, exec/<tag>/ live below it)
#   EXP3_PY    python of the pinned cluster stack (torch 2.14.1+cu126, transformers 5.23.0)
#   EXP3_HF    shared Hugging Face cache (read-only, offline)
# The code runs from an immutable, clean checkout ${EXP3_BASE}/exec/<tag>/ whose HEAD carries a research-EXP3-* tag.
set -euo pipefail
: "${EXP3_BASE:?set EXP3_BASE}" "${EXP3_PY:?set EXP3_PY}" "${EXP3_HF:?set EXP3_HF}"
EXP3_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EXP3_CODE
cd "${EXP3_CODE}"
EXP3_TAG="$(basename "${EXP3_CODE}")"
export EXP3_TAG
[[ "${EXP3_TAG}" =~ ^research-EXP3- ]] || { echo "${EXP3_CODE} is not named after a research-EXP3-* tag: refused"; exit 2; }
git tag --points-at HEAD | grep -qxF "${EXP3_TAG}" || { echo "HEAD does not carry tag ${EXP3_TAG}: refused"; exit 2; }
[[ "${EXP3_CODE}" == "${EXP3_BASE}/exec/${EXP3_TAG}" ]] || { echo "code must run from \${EXP3_BASE}/exec/${EXP3_TAG}: refused"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
export EXP3_PARAMS="${EXP3_CODE}/notes/research/paperA_cpu/designs/EXP3_parameters.md"
[[ -f "${EXP3_PARAMS}" ]] || { echo "no parameters addendum at ${EXP3_PARAMS}: refused"; exit 2; }
# The addendum's DESIGN_FREEZE_TAG must exist and be an ancestor of (or equal to) the execution tag.
FREEZE_TAG="$("${EXP3_PY}" -c 'import sys; from wf.research.ds_pa import exp3_params as P; print(P.load(sys.argv[1])["DESIGN_FREEZE_TAG"])' "${EXP3_PARAMS}")"
git rev-parse -q --verify "refs/tags/${FREEZE_TAG}" >/dev/null || { echo "freeze tag ${FREEZE_TAG} missing: refused"; exit 2; }
git merge-base --is-ancestor "${FREEZE_TAG}" HEAD || { echo "HEAD does not contain ${FREEZE_TAG}: refused"; exit 2; }
# A cluster job never runs the mock scorer (exp3_score refuses --mock when EXP3_CLUSTER=1).
export EXP3_CLUSTER=1
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export PYTHONPATH="${EXP3_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${EXP3_HF}" HF_HUB_CACHE="${EXP3_HF}" TRANSFORMERS_CACHE="${EXP3_HF}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XDG_CACHE_HOME="${EXP3_BASE}/.cache"
export EXP3_RUN="${EXP3_RUN_NAME:-main}"
export EXP3_RUNDIR="${EXP3_BASE}/runs/${EXP3_RUN}"
mkdir -p "${EXP3_BASE}/weights" "${EXP3_BASE}/logs" "${EXP3_RUNDIR}" "${XDG_CACHE_HOME}"
