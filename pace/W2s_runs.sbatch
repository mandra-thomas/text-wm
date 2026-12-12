#!/bin/bash
#SBATCH --job-name=W2s-runs
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s/logs/%x_%j.err
# W2s GPU job (design section 7): the engineering smoke (3 steps of each version, under smoke/), its gate
# (gates/smoke_gate.json: both finished with finite losses), then every planned run in wf.research.w2s.config.RUN_ORDER
# (complete broken/sham pairs of the absent arm first). Finished runs are skipped, partial ones resume.
source /storage/ice1/2/1/gmat3/research/W2s/code/pace/W2s_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv || true
G="${W2S_ROOT}/gates"
python_gate() { "${PY}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1"; }
python_gate "${G}/data_gate.json" || { echo "data gate not passed; exiting without work"; exit 0; }
if [[ ! -f "${G}/smoke_gate.json" ]]; then
  ok=1
  for v in broken sham; do
    a=X; [[ "${v}" == sham ]] && a=N
    "${PY}" -m wf.research.w2s.run --version "${v}" --arm "${a}" --seed 7 --smoke || ok=0
    "${PY}" - "${W2S_ROOT}/smoke/${v}_${a}_s7" <<'PYEOF' || ok=0
import json, math, sys
from pathlib import Path
d = Path(sys.argv[1])
m = [json.loads(x) for x in (d / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
assert (d / "DONE.json").exists() and [x["step"] for x in m] == [1, 2, 3] and all(math.isfinite(x["loss"]) for x in m)
print("smoke", d.name, [round(x["loss"], 4) for x in m], json.loads((d / "DONE.json").read_text())["competence"])
PYEOF
  done
  echo "{\"pass\": $([[ ${ok} == 1 ]] && echo true || echo false), \"written\": \"$(date -Is)\"}" > "${G}/smoke_gate.json"
  find "${W2S_ROOT}/smoke" \( -name final -o -name "adapter_*" \) -type d -prune -exec rm -rf {} +
fi
python_gate "${G}/smoke_gate.json" || { echo "smoke gate not passed; no runs"; exit 0; }
rc=0
for r in $("${PY}" -c 'from wf.research.w2s.config import RUN_ORDER; print(" ".join(f"{v}:{a}:{s}" for v, a, s in RUN_ORDER))'); do
  IFS=: read -r v a s <<< "${r}"
  [[ -f "${W2S_ROOT}/runs/olmo2-1b_${v}_${a}_s${s}/DONE.json" ]] && { echo "${r}: already done"; continue; }
  echo "=== ${r} $(date)"
  "${PY}" -m wf.research.w2s.run --version "${v}" --arm "${a}" --seed "${s}" || { echo "FAILED ${r}"; rc=1; }
done
echo "=== END $(date) rc=${rc} ==="
exit "${rc}"
