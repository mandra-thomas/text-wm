# Paper A state-and-belief (PA-SB) shared preamble for every pace/research/PA_*.sbatch (design section 10).
# The job environment is rebuilt here, so nothing from the login shell's development settings reaches a frozen job.
set -euo pipefail
export PA_ROOT="${PA_ROOT:-/storage/ice1/2/1/gmat3/research/PA}"
export PA_CODE="${PA_ROOT}/code"
cd "${PA_CODE}"
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} is set: refused"; exit 2; }; done
export PYTHONPATH="${PA_CODE}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
export XDG_CACHE_HOME="${PA_ROOT}/.cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TWPY=/storage/ice1/2/1/gmat3/research/F2/twenv/bin/python      # TextWorld 1.8.0 (F2's build environment)
export SERVE2=/storage/ice1/2/1/gmat3/envs/serve2                      # transformers 5.23.0, torch 2.14.1
export PY="${SERVE2}/bin/python"
mkdir -p "${PA_ROOT}/logs" "${PA_ROOT}/gates" "${XDG_CACHE_HOME}"
echo "=== ${SLURM_JOB_NAME:-PA} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) ==="
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
git describe --exact-match --tags HEAD 2>/dev/null | grep -qE '^research-paperA-state-belief-(frozen|deviation)-' \
  || { echo "HEAD is not at a research-paperA-state-belief-frozen-* tag: refused"; exit 2; }
gate_pass() { "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get(sys.argv[2]) is True else 1)' "$1" "${2:-pass}" 2>/dev/null; }
