# Follow-up studies (FU) shared preamble, sourced by pace/research/FU_job.sbatch and FU_submit.sh.
# The code directory is the directory this file sits in, two levels up: an immutable per-tag execution checkout
# /storage/ice1/2/1/gmat3/research/FU/exec/<tag>/ that is never re-checked-out. Outputs go to FU/runs/.
set -euo pipefail
export FU_BASE=/storage/ice1/2/1/gmat3/research/FU
FU_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export FU_CODE
export FU_RUNS="${FU_BASE}/runs"
cd "${FU_CODE}"
# the execution directory's name must be one of the FU tags HEAD carries (git tag --points-at; review finding 19)
FU_TAG="$(basename "${FU_CODE}")"
export FU_TAG
if [[ -z "${FU_DEV:-}" ]]; then
  [[ "${FU_TAG}" =~ ^research-FU-(design-frozen|deviation)- ]] || { echo "${FU_CODE} is not named after a research-FU-design-frozen-* or -deviation-* tag: refused"; exit 2; }
  git tag --points-at HEAD | grep -qxF "${FU_TAG}" || { echo "HEAD does not carry the tag ${FU_TAG}: refused"; exit 2; }
  [[ "${FU_CODE}" == "${FU_BASE}/exec/${FU_TAG}" ]] || { echo "code must run from ${FU_BASE}/exec/${FU_TAG}, not ${FU_CODE}: refused"; exit 2; }
  [[ -z "$(git status --porcelain)" ]] || { echo "dirty execution checkout: refused"; exit 2; }
else
  [[ "${FU_RUNS}" == "${FU_BASE}/runs" ]] && export FU_RUNS="${FU_BASE}/dev_runs"
fi
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do
  if [[ -z "${FU_DEV:-}" && -n "${!v:-}" ]]; then echo "${v} is set: refused"; exit 2; fi
done
export PYTHONPATH="${FU_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="${FU_BASE}/.cache"
export PY_SERVE=/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python   # transformers 4.51.3 (natcons anchors)
export PY_SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python          # transformers 5.23.0 (PA-SB, LS)
# PA-SB's items are read from here (items/ and gates/cue_gate.json only; nothing else under the PA-SB root)
export FU_SB_ROOT="${FU_SB_ROOT:-/storage/ice1/2/1/gmat3/research/PA}"
fu_py() {  # <study>: the interpreter of the study it follows
  case "$1" in sbmech|lsmech) echo "${PY_SERVE2}" ;; nreg) echo "${PY_SERVE}" ;; *) echo "unknown study $1" >&2; return 2 ;; esac
}
fu_models() {  # <study>: default model list (space-separated)
  case "$1" in sbmech) echo "qwen3-8b olmo2-7b-instruct" ;; lsmech) echo "qwen3-8b llama3.1-8b" ;;
    nreg) echo "qwen3-8b olmo2-7b" ;; *) return 2 ;; esac
}
mkdir -p "${FU_RUNS}" "${FU_BASE}/logs" "${XDG_CACHE_HOME}"
