#!/bin/bash
#SBATCH --job-name=W2s2-calib
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.err
# W2s2 calibration job (design sections 6 and 10). The two calibration runs (coded, unmodified sample, neutral line
# only); then, only if both finished, the competence gate (gates/calib_gate.json) and the timing gate
# (gates/timing_gate.json), each written once. Only if the competence gate passed: a 3-step smoke of the main path
# (broken seed 16, checkpoint scoring and the full final plan, under smoke/, never read); gates/smoke_gate.json is
# written only if the smoke process finished, so a crash leaves no gate and can be resubmitted.
# Exit 1 = infrastructure (no gate of record written); exit 0 = gates written. Implementation review F2, M9.
source "${W2S2_CODE:-/storage/ice1/2/1/gmat3/research/W2s2/code}/pace/W2s2_env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
G="${W2S2_ROOT}/gates"
gate_pass "${G}/data_gate.json" || { echo "data gate not passed; exiting without work"; exit 0; }
seeds="$("${PY}" -c 'from wf.research.w2s2.config import SEEDS_CALIB; print(" ".join(map(str, SEEDS_CALIB)))')"
if [[ ! -f "${G}/calib_gate.json" ]]; then
  for s in ${seeds}; do
    [[ -f "${W2S2_ROOT}/runs/olmo2-1b_calib_X_s${s}/DONE.json" ]] && { echo "calib ${s}: already done"; continue; }
    echo "=== calib ${s} $(date)"
    "${PY}" -m wf.research.w2s2.run --calib --seed "${s}" || echo "FAILED calib ${s}"
  done
fi
"${PY}" scripts/research/W2s2_calib_gate.py || { echo "calibration incomplete: no gate written (infrastructure)"; exit 1; }
gate_pass "${G}/calib_gate.json" || { echo "calibration gate NOT passed: W2s2 stops (no smoke)"; exit 0; }
gate_pass "${G}/timing_gate.json" || { echo "timing condition NOT met: the main job cannot start (no smoke; confirming review M9)"; exit 0; }
if [[ ! -f "${G}/smoke_gate.json" ]]; then
  rm -rf "${W2S2_ROOT}/smoke/olmo2-1b_broken_X_s16"
  "${PY}" -m wf.research.w2s2.run --smoke || { echo "smoke crashed: no smoke gate written (infrastructure)"; exit 1; }
  ok=1
  "${PY}" - "${W2S2_ROOT}/smoke/olmo2-1b_broken_X_s16" <<'PYEOF' || ok=0
import json, math, sys
from pathlib import Path
d = Path(sys.argv[1])
m = [json.loads(x) for x in (d / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
assert (d / "DONE.json").exists() and [x["step"] for x in m] == [1, 2, 3] and all(math.isfinite(x["loss"]) for x in m)
assert all("ckpt" in x for x in m), "checkpoint scoring did not run at every smoke step"
n = sum(1 for _ in (d / "eval" / "items.jsonl").open())
assert n > 10000, n
print("smoke", [round(x["loss"], 4) for x in m], "final records", n, json.loads((d / "DONE.json").read_text())["gpu"])
PYEOF
  echo "{\"pass\": $([[ ${ok} == 1 ]] && echo true || echo false), \"written\": \"$(date -Is)\"}" > "${G}/smoke_gate.json"
  find "${W2S2_ROOT}/smoke" \( -name final -o -name "adapter_*" \) -type d -prune -exec rm -rf {} +
fi
echo "calib gate: pass; timing gate: pass; smoke gate: $(gate_pass "${G}/smoke_gate.json" && echo pass || echo 'NOT passed')"
echo "=== END $(date) ==="
exit 0
