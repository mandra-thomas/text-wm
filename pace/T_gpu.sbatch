#!/bin/bash
#SBATCH --job-name=T-gpu
#SBATCH --no-requeue
#SBATCH --nice=300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=gpu-l40s|gpu-a40
#SBATCH --output=logs/T_gpu_%j.out
#SBATCH --error=logs/T_gpu_%j.err
#
# Study T scoring (notes/research/T_stages_design.md, section 9). Set before sbatch (never through --export=ALL,X=..):
#   T_UNITS   space-separated units "<ckpt>/<formats joined by +>" or "<ckpt>@<A2 run>/aformat",
#             e.g. "olmo7b-base/tx olmo7b-sft/tx+chat olmo7b-base@S_s1/aformat"
#   T_LIMIT   smoke only: pairs per item set
# Wall time is set at submission (-t). Freeze guard as X2's: the smoke runs at the tag's commit; a main job at the tag
# or a notes-only descendant, and only if the smoke gate (gates/smoke_gate.json) passed at the tag's commit and lists
# every requested unit. A downloaded checkpoint lives in node-local /tmp for one unit and is deleted after it (and by
# the trap at exit). An infrastructure failure of a unit (download or free space: exit 75) is retried once inside the
# job; every retry is logged. A scientific check (tokenization, revision, provenance) is never retried.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/train
SHARED=/storage/ice1/2/1/gmat3/hfcache
T_ROOT=/storage/ice1/2/1/gmat3/research/T
LOCAL="/tmp/wf_T_${SLURM_JOB_ID:-local}"
trap 'rm -rf "${LOCAL}"' EXIT
mkdir -p logs "${T_ROOT}/logs"
TAG=$(git describe --tags --match 'research-T-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) || { echo "no T freeze tag at or below HEAD: refused"; exit 2; }
TAG_COMMIT=$(git rev-list -n 1 "${TAG}")
export T_TAG_COMMIT="${TAG_COMMIT}"  # the resume key: a resubmission at a notes-only descendant continues the unit
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
if [[ -n "${T_LIMIT:-}" ]]; then
  [[ "$(git rev-parse HEAD)" == "${TAG_COMMIT}" ]] || { echo "smoke must run at the freeze tag ${TAG}: refused"; exit 2; }
else
  if [[ "$(git rev-parse HEAD)" != "${TAG_COMMIT}" ]]; then
    OUTSIDE=$(git diff --name-only "${TAG}..HEAD" | grep -v '^notes/' || true)
    [[ -z "${OUTSIDE}" ]] || { echo "HEAD differs from ${TAG} outside notes/: refused"; exit 2; }
  fi
  # run only the requested units the gate lists; the others are logged and reported as not scored
  RUN=$(python3 - "${T_ROOT}/gates/smoke_gate.json" "${TAG_COMMIT}" "${T_UNITS:?}" <<'PY'
import json, sys
try:
    g = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    g = {}
if g.get("pass") is True and g.get("commit") == sys.argv[2]:
    print(" ".join(u for u in sys.argv[3].split() if u in g.get("units", [])))
PY
)
  for u in ${T_UNITS}; do
    [[ " ${RUN} " == *" ${u} "* ]] || echo "GATE refuses unit ${u} (job ${SLURM_JOB_ID:-})" | tee -a "${T_ROOT}/logs/gate_refusals.log"
  done
  [[ -n "${RUN}" ]] || { echo "smoke gate missing, failed, or from another commit: no work done"; exit 0; }
  T_UNITS="${RUN}"
fi
echo "=== T [${T_UNITS:?}] limit=${T_LIMIT:-none} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} job=${SLURM_JOB_ID:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
df -h /tmp | tail -1 || true
activate_serve
python -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v[:2] == ("2.14.1+cu126", "5.23.0"), v'
EXTRA=()
[[ -n "${T_LIMIT:-}" ]] && EXTRA+=(--limit "${T_LIMIT}")

ckpt_cache() { python -c "from wf.research.T.config import CKPTS; print(CKPTS['$1']['cache'])"; }

run_unit() {  # $1 = unit spec; returns 0 ok, 75 infrastructure failure, other = scientific/code failure
  local spec="$1" ck fmts adapter cache rec
  ck="${spec%%/*}"; fmts="${spec#*/}"; fmts="${fmts//+/,}"
  adapter=""
  if [[ "${ck}" == *@* ]]; then adapter="${ck#*@}"; ck="${ck%@*}"; fi
  cache=$(ckpt_cache "${ck}")
  if [[ "${cache}" == "local" ]]; then
    rm -rf "${LOCAL}"; mkdir -p "${LOCAL}/hub"
    # the download is the only step with the Hub reachable; the token is never printed
    # (every Hub and Xet cache goes to node-local disk, so nothing is written to scratch)
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HOME="${LOCAL}/hf" HF_XET_CACHE="${LOCAL}/xet" \
      HF_HUB_CACHE="${LOCAL}/hub" python -m wf.research.T.fetch --ckpt "${ck}" --dest "${LOCAL}/hub" || return $?
    rec="${LOCAL}/hub/fetch_record_${ck}.json"
    HF_HUB_CACHE="${LOCAL}/hub" TRANSFORMERS_CACHE="${LOCAL}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python -m wf.research.T.score --ckpt "${ck}" --formats "${fmts}" --out-root "${T_ROOT}" \
        --fetch-record "${rec}" ${EXTRA[@]+"${EXTRA[@]}"} || return $?
    rm -rf "${LOCAL}"
  else
    HF_HUB_CACHE="${SHARED}" TRANSFORMERS_CACHE="${SHARED}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python -m wf.research.T.score --ckpt "${ck}" ${adapter:+--adapter "${adapter}"} --formats "${fmts}" \
        --out-root "${T_ROOT}" ${EXTRA[@]+"${EXTRA[@]}"} || return $?
  fi
  return 0
}

rc=0
for u in ${T_UNITS}; do
  echo "--- unit ${u} $(date)"
  set +e; run_unit "${u}"; r=$?; set -e
  if [[ ${r} -eq 75 ]]; then
    echo "RETRY unit ${u}: infrastructure failure (exit 75) at $(date); one retry" | tee -a "${T_ROOT}/logs/retries.log"
    set +e; run_unit "${u}"; r=$?; set -e
  fi
  if [[ ${r} -ne 0 ]]; then
    echo "UNIT FAILED ${u} exit ${r}" | tee -a "${T_ROOT}/logs/unit_failures.log"
    rc=1
  fi
done
echo "=== T END $(date) rc=${rc} ==="
exit ${rc}
