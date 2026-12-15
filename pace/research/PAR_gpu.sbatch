#!/bin/bash
#SBATCH --job-name=PAR-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#
# PAR (Paper A robustness; notes/research/paperA_robustness_design.md). Submitted only by pace/research/PAR_submit.sh,
# which sets -A, -q, -p, --constraint, --mem, -t, --nice, --deadline, --output and the variables below:
#   PAR_EXEC   the immutable per-tag execution directory (a fresh clone at the tag; never a shared code/ checkout)
#   PAR_ROOT   outputs (/storage/ice1/2/1/gmat3/research/PAR/runs)
#   PAR_MODEL  one roster tag (main) or a colon-separated list (smoke)
#   PAR_SHA    the commit the submit helper verified; the job refuses any other
#   PAR_PLAN   minimal | preferred | expanded | expanded27
#   PAR_STAGE  main (the reasoning cell of expanded plans runs at its end) | smoke
# Every stage resumes from saved units; DONE.json markers are written atomically; the competence gate
# (ROOT/gates/<model>.json) is written before any evaluation prompt is scored.
set -euo pipefail
EXEC="${PAR_EXEC:?}"; ROOT="${PAR_ROOT:?}"; MODEL="${PAR_MODEL:?}"; PLAN="${PAR_PLAN:?}"; STAGE="${PAR_STAGE:?}"
for v in WF_MOCK_ENV WF_MOCK_AGENT WF_MOCK_SCORE; do [[ -z "${!v:-}" ]] || { echo "${v} set: refused"; exit 2; }; done
# Slurm runs a spooled copy of this script, so the execution directory is checked by path, tag and cleanliness
[[ ! -L "${EXEC}" && "$(cd "${EXEC}" && pwd -P)" == /storage/ice1/2/1/gmat3/research/PAR/exec/research-paperA-robustness-* ]] \
  || { echo "PAR_EXEC is not a per-tag execution directory: refused"; exit 2; }
cd "${EXEC}"
[[ "$(git describe --exact-match --tags HEAD)" == "$(basename "${EXEC}")" ]] || { echo "tag is not the directory name: refused"; exit 2; }
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-robustness-(frozen|deviation)-' \
  || { echo "not at a PAR freeze or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=all)" ]] || { echo "dirty execution directory: refused"; exit 2; }
[[ "$(git rev-parse HEAD)" == "${PAR_SHA:?}" ]] || { echo "execution directory is not at the submitted commit: refused"; exit 2; }
module load anaconda3/2023.03 2>/dev/null || true
export PATH=/storage/ice1/2/1/gmat3/envs/serve2/bin:${PATH}
export PYTHONPATH="${EXEC}" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${ROOT}/cache" TRITON_CACHE_DIR="${ROOT}/cache/triton" TORCHINDUCTOR_CACHE_DIR="${ROOT}/cache/inductor"
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
mkdir -p "${ROOT}/cache"
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
python -m wf.research.par.items --check
echo "=== PAR ${STAGE} ${MODEL} plan=${PLAN} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model>: stronger models are downloaded node-local and hashed against the committed manifest
  cleanup
  export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
  local w
  w=$(python -c "from wf.research.ls.models import ROSTER; print(ROSTER['$1'].weights)")
  if [[ "${w}" == "local" ]]; then
    LOCAL="${TMPDIR:-/tmp}/par_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" "${ROOT}/weights"
    echo "=== weights: download $1 into ${LOCAL} $(date) ==="
    HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" python -m wf.research.ls.weights --model "$1" --cache "${LOCAL}" \
      --out "${ROOT}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
    echo "=== weights verified $(date) ==="
    export HF_HUB_CACHE="${LOCAL}"
  fi
}

case "${STAGE}" in
  smoke)
    rc=0
    for m in ${MODEL//:/ }; do
      weights "${m}" || { rc=1; continue; }
      python -m wf.research.par.score --model "${m}" --plan "${PLAN}" --root "${ROOT}" --stage smoke || rc=1
      cleanup
    done
    python -m wf.research.par.cost --smoke "${ROOT}" --out "${ROOT}/smoke/cost.json" || rc=1
    MARK=SMOKE_DONE.json; [[ "${MODEL}" == qwen3.5-9b ]] && MARK=SMOKE9B_DONE.json
    [[ ${rc} == 0 ]] && python - "${ROOT}/smoke/${MARK}" "$(git describe --exact-match --tags HEAD)" <<'PY'
import json, os, sys, time
p, tag = sys.argv[1], sys.argv[2]
tmp = p + ".tmp"
json.dump({"tag": tag, "time": time.strftime("%F %T"), "job": os.environ.get("SLURM_JOB_ID")}, open(tmp, "w"))
os.replace(tmp, p)
PY
    echo "=== PAR smoke END $(date) rc=${rc} ==="
    exit ${rc} ;;
  main)
    weights "${MODEL}"
    python -m wf.research.par.score --model "${MODEL}" --plan "${PLAN}" --root "${ROOT}" --stage main ;;
  *) echo "unknown stage ${STAGE}"; exit 2 ;;
esac
echo "=== PAR ${STAGE} ${MODEL} END $(date) ==="
