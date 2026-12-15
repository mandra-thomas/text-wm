#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/MXK/logs/%x_%j.err
# All eligible models in sequence on one GPU (cheapest first), each: goal-free lines, stage 2 gate, goal lines; then always the
# analysis: the final one if every model is finished, else a provisional one. Set by MXK_submit.sh only: MXK_CODE_HINT, MXK_STAGE
# (main|analyse|provisional), MXK_LIMIT_S, MXK_FINAL. Exit 75: left before loading anything, because it could have delayed another job.
# A model that fails does not stop the others. Rerun to resume: saved items are skipped. Exit 3: stopped cleanly before the limit.
# All eligible models have shared weights, so MX's node-local download is not needed; a "local" model is refused.
source "${MXK_CODE_HINT:?}/pace/research/MXK_env.sh"
STOP=$(( $(date +%s) + ${MXK_LIMIT_S:?} - 420 ))
echo "=== MXK ${MXK_STAGE:?} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${MXK_TAG} commit=$(git rev-parse --short HEAD)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
analyse() { "${PY}" -m wf.research.mxk.analyse --root "${MXK_RUNS}" --id "${SLURM_JOB_ID}" ${MXK_FINAL:+--final}; }
if [[ "${MXK_STAGE}" != main ]]; then analyse; exit $?; fi
"${PY}" -u "${MXK_CODE}/pace/research/MXK_launch.py" --check-start || { r=$?; echo "=== MXK not started, exit ${r}"; exit "${r}"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
"${PY}" - <<'PY' || exit 2
import torch, transformers
from wf.research.ls.models import ROSTER
from wf.research.mxk import eligibility as E
v, p = (torch.__version__, transformers.__version__), torch.cuda.get_device_properties(0)
ms = E.load()["run_order"]
ok = v == ("2.14.1+cu126", "5.23.0") and any(x in p.name for x in ("L40S", "H100", "H200")) and all(ROSTER[m].weights == "shared" for m in ms)
print("stack", v, "card", p.name, f"{p.total_memory / 1e9:.0f} GB", "models", ms, "ok" if ok else "refused")
raise SystemExit(0 if ok else 1)
PY
rc=0
for m in $("${PY}" -c 'from wf.research.mxk import eligibility as E; print(*E.load()["run_order"])'); do
  if (( $(date +%s) > STOP )); then echo "=== stop before ${m}"; rc=3; break; fi
  echo "=== ${m} $(date)"; r=0
  "${PY}" -m wf.research.mxk.run score --model "${m}" --root "${MXK_RUNS}" --stop-epoch "${STOP}" || r=$?
  echo "=== ${m} exit ${r} $(date)"
  (( r == 0 )) || rc=${r}
  if (( r == 3 )); then break; fi
done
ar=0; analyse || ar=$?
(( rc != 0 )) || rc=${ar}
echo "=== MXK END $(date) rc=${rc}"
exit ${rc}
