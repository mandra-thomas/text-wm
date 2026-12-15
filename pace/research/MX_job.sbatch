#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/MX/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/MX/logs/%x_%j.err
# One MX stage for several models in sequence on one GPU. Set by MX_submit.sh only: MX_CODE_HINT, MX_STAGE
# (practice|main|full|analyse; full = practice, gate, then main if the gate passes, for models that wait long for a card), MX_MODELS (colon-separated), MX_WORLDS, MX_LIMIT_S. A model that fails does not stop the others.
# Resumable: rerun the same stage; saved items are skipped. Weights missing from the shared cache go to node-local disk,
# are hashed against the committed manifest (LS's route) and removed at the end.
source "${MX_CODE_HINT:?}/pace/research/MX_env.sh"
STOP=$(( $(date +%s) + ${MX_LIMIT_S:?} - 420 ))
echo "=== MX ${MX_STAGE:?} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${MX_TAG} commit=$(git rev-parse --short HEAD) models=${MX_MODELS:?}"
if [[ "${MX_STAGE}" == analyse ]]; then
  "${PY}" -m wf.research.mx.analysis --root "${MX_RUNS}" --out-dir "${MX_RUNS}/analysis_${SLURM_JOB_ID}"
  exit $?
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
# the card is checked before any weights are loaded or downloaded (a constraint once placed a job on a 40 GB A100)
"${PY}" - "${MX_MODELS}" <<'PY' || exit 2
import sys
import torch
from wf.research.ls.models import ROSTER
p = torch.cuda.get_device_properties(0)
gb, need = p.total_memory / 1e9, max(ROSTER[m].gpu_min_gb for m in sys.argv[1].split(":"))
ok = any(x in p.name for x in ("L40S", "A100", "H100", "H200")) and gb >= need * 0.93
print(f"card {p.name} {gb:.0f} GB, needed {need} GB:", "ok" if ok else "wrong card, refused")
sys.exit(0 if ok else 1)
PY
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model>: sets the hub cache; downloads to node-local disk when LS's roster says "local"
  cleanup
  export HF_HUB_CACHE="${SHARED_HF}" TRANSFORMERS_CACHE="${SHARED_HF}"
  if [[ "$("${PY}" -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")" == local ]]; then
    LOCAL="${TMPDIR:-/tmp}/mx_hf_${SLURM_JOB_ID:-local}_$1"
    mkdir -p "${LOCAL}" "${MX_RUNS}/weights" || return 1
    echo "--- download $1 $(date)"
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.ls.weights --model "$1" \
      --cache "${LOCAL}" --out "${MX_RUNS}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
    echo "--- weights verified $(date)"
    export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}"
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
rc=0
for m in ${MX_MODELS//:/ }; do
  if (( $(date +%s) > STOP )); then echo "=== stop before ${m}"; rc=3; break; fi
  if [[ "${MX_STAGE}" == main ]] && ! "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["evaluate"] else 1)' "${MX_RUNS}/gates/${m}.json"; then
    echo "=== ${m}: practice gate absent or not passed; nothing scored"; continue
  fi
  echo "=== ${m} $(date)"
  weights "${m}" || { echo "=== ${m}: weights failed"; rc=1; continue; }
  r=0
  if [[ "${MX_STAGE}" == practice || "${MX_STAGE}" == full ]]; then
    "${PY}" -m wf.research.mx.score practice --model "${m}" --root "${MX_RUNS}" --stop-epoch "${STOP}" || r=$?
  fi
  if [[ "${MX_STAGE}" != practice ]] && (( r == 0 )); then   # eval itself scores nothing if the gate did not pass
    "${PY}" -m wf.research.mx.score eval --model "${m}" --root "${MX_RUNS}" --worlds "${MX_WORLDS:?}" --stop-epoch "${STOP}" || r=$?
  fi
  echo "=== ${m} exit ${r} $(date)"
  (( r == 0 )) || rc=${r}
done
cleanup
echo "=== MX ${MX_STAGE} END $(date) rc=${rc}"
exit ${rc}
