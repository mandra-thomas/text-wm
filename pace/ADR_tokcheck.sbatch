#!/bin/bash
#SBATCH --job-name=ADR-tokcheck
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0
#SBATCH --output=logs/ADR_tokcheck_%j.out
#SBATCH --error=logs/ADR_tokcheck_%j.err
#
# ADR pre-freeze token and template checks (design section 11, m6; CPU, no GPU), submitted by
# `pace/ADR_submit.sh tokcheck` (which also passes --exclude of the two nodes with uncorrectable ECC errors). It runs
# exactly the two commands of the design with the shared Hugging Face cache, offline, and writes
# ADR_ROOT/tokcheck/tokcheck_mistral.json and ADR_ROOT/tokcheck/tokcheck_qwen3-8b.json. ADR_submit.sh refuses to
# submit mistral-7b-v0.3 or qwen3-8b until its file shows G-TOK_pass and revision_ok at the required full revision.
# A third, non-gating command records the Gemma prompt as the scorer renders it (tokcheck_gemma4-31b-it.json).
# Environment: ADR_ROOT, ADR_CODE, ADR_SERVE_ENV, ADR_HF_CACHE (as in pace/ADR_gpu.sbatch).
set -euo pipefail
ROOT="${ADR_ROOT:?}"; CODE="${ADR_CODE:?}"; SERVE="${ADR_SERVE_ENV:?}"; SHARED_CACHE="${ADR_HF_CACHE:?}"
cd "${CODE}"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" HF_HUB_CACHE="${SHARED_CACHE}" TRANSFORMERS_CACHE="${SHARED_CACHE}"
export HF_HUB_OFFLINE=1
unset WF_ADR_TEST
activate_serve
mkdir -p "${ROOT}/tokcheck"
echo "=== ADR tokcheck START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
rc=0
python -m wf.research.adr.tokcheck --model mistralai/Mistral-7B-Instruct-v0.3 --revision c170c708c41dac9275d15a8fff4eca08d52bab71 --kind mistral --out "${ROOT}/tokcheck/tokcheck_mistral.json" || rc=1
python -m wf.research.adr.tokcheck --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --kind qwen3 --out "${ROOT}/tokcheck/tokcheck_qwen3-8b.json" || rc=1
# Non-gating record (not read by tokcheck.verify; its exit status does not change rc): the exact Gemma prompt the
# scorer sends (its own template under the LS roster pins), G-TOK on it, equals_design_pinned and the prompt tail.
python -m wf.research.adr.tokcheck --model google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --kind gemma4 --out "${ROOT}/tokcheck/tokcheck_gemma4-31b-it.json" \
  || echo "gemma4 token check: nonzero exit (non-gating; read the file)"
echo "=== ADR tokcheck END $(date) rc=${rc} ==="
exit "${rc}"
