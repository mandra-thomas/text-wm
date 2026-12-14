# Paper A ALFWorld studies 6 and 7: shared preamble of every pace/paperA_*.sbatch (design section 8).
# The frozen checkout is ${PA_ROOT}/code at a research-paperA-alfworld-validity-(frozen|deviation)-* tag, clean.
# PA_DEV=1 (development tree under ${PA_ROOT}/dev/ only) skips the tag check; it never runs from the frozen root.
set -euo pipefail
export PA_ROOT="${PA_ROOT:-/storage/ice1/2/1/gmat3/research/PA67}"
export PA_CODE="${PA_CODE:-${PA_ROOT}/code}"
cd "${PA_CODE}"
# Set before _common.sh, which derives its defaults from them (review finding 14). The ALFWorld json_2.1.1 data on ICE
# is in ~/.cache/alfworld (checked 2026-12-14: train 2435, valid_train 200, valid_seen 242, valid_unseen 85 task
# folders); ${WORD2WORLD_ROOT}/data/alfworld is empty in this checkout.
export WORD2WORLD_ROOT=/storage/ice1/2/1/gmat3/text-wm/third_party/Word2World
export ALFWORLD_DATA="${HOME}/.cache/alfworld"
# shellcheck disable=SC1091
source "${PA_CODE}/pace/_common.sh"   # activate_serve, start/stop_alfworld_server (per-job port and pid file)
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${PA_CODE}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${PA_ROOT}/logs" "${PA_ROOT}/items" "${PA_ROOT}/gates" "${PA_ROOT}/runs" "${PA_ROOT}/smoke" "${PA_ROOT}/analysis"
TAG_RE='^research-paperA-alfworld-validity-(frozen|deviation)-'
if [[ -n "${PA_DEV:-}" ]]; then
  [[ "${PA_ROOT}" == /storage/ice1/2/1/gmat3/research/PA67/dev/* ]] || { echo "PA_DEV set outside a dev tree; refusing"; exit 1; }
  export WF_PAPERA_DEV=1
else
  [[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
  git describe --exact-match --tags HEAD 2>/dev/null | grep -qE "${TAG_RE}" || { echo "not at a Paper A ALFWorld tag; refusing"; exit 1; }
fi
echo "=== ${SLURM_JOB_NAME:-paperA} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) ==="
gate_pass() { python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1" 2>/dev/null; }
serve2_check() {
  activate_serve
  python -c 'import torch, transformers, importlib.util as u; v=(torch.__version__, transformers.__version__); assert v == ("2.14.1+cu126", "5.23.0"), v; assert u.find_spec("kernels") is None, "kernels importable"; print("stack", v)'
}
