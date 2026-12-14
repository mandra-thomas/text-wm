# W9 v2 shared preamble (every pace/research/W9v2_*.sbatch). Frozen checkout at a research-W9v2-* tag, clean tree.
set -euo pipefail
export W9V2_ROOT="${W9V2_ROOT:-/storage/ice1/2/1/gmat3/research/W9v2}"
export W9V2_CODE="${W9V2_CODE:-${W9V2_ROOT}/code}"
cd "${W9V2_CODE}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${W9V2_CODE}" PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
"${PY}" -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
export BASE_1B="$("${PY}" -c 'import json; print(json.load(open("/storage/ice1/2/1/gmat3/research/olmo_revisions.json"))["allenai/OLMo-2-0425-1B"]["path"])')"
COMMIT="$(git rev-parse HEAD)"; export COMMIT
echo "=== ${SLURM_JOB_NAME:-} START $(date) host=$(hostname) commit=${COMMIT} tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) ==="
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 1; }
git describe --exact-match --tags HEAD 2>/dev/null | grep -qE '^research-W9v2-' || { echo "not at a research-W9v2-* tag; refusing"; exit 1; }
gate_pass() { "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1" 2>/dev/null; }
# no round starts after STOP_AT: the job's time limit (W9V2_LIMIT_S, set at submission) minus 10 minutes, and never
# after the deadline 2026-12-16 21:00 EST
START_S=$(date +%s)
DEADLINE_S=$(date -d "2026-12-16 21:00:00 EST" +%s)
STOP_AT=$(( START_S + ${W9V2_LIMIT_S:?W9V2_LIMIT_S must be set at submission} - 600 ))
(( STOP_AT > DEADLINE_S - 300 )) && STOP_AT=$(( DEADLINE_S - 300 ))
export STOP_AT
mkdir -p "${W9V2_ROOT}/gates" "${W9V2_ROOT}/logs"
