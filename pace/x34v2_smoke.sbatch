#!/bin/bash
#SBATCH --job-name=X34v2-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:50:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/X34v2_smoke_%j.out
#SBATCH --error=logs/X34v2_smoke_%j.err
#
# X34 v2 smoke (design §9 step 4): NEUTRAL LINE ONLY (R1 and R2), four models in turn, on 40 dry v2 items plus v1
# practice items (20 BabyAI, 20 τ; OLMo skips τ by v1's context rule). No evaluation item, no aligned or swapped arm:
# the scorer's smoke path cannot render one. Then the smoke gate: finite scores, prompt identity with the dry build's
# manifest, measured seconds per call per model and kind -> gates/smoke_gate.json. Submitted by pace/x34v2_submit.sh
# (-p ice-gpu, --constraint from the config, afterok on every tokenization check).
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/x34v2_common.sh"
if python3 -c 'import json,sys; g=json.load(open(sys.argv[1])); sys.exit(0 if g["pass"] is True and g.get("commit") == sys.argv[2] else 1)' "${R2}/gates/smoke_gate.json" "${X34V2_COMMIT}" 2>/dev/null; then
  echo "smoke gate already passed at this commit: nothing to do"; exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
use_env gpu
python -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
dry=$(python -c 'import json,sys; g=json.load(open(sys.argv[1])); assert g["shared"]["pass"] is True; i=g["inputs"]; print(i["dry"]["path"], i["dry"]["sha256"], i["practice"]["path"], i["practice"]["sha256"])' "${R2}/gates/build_gate.json")
read -r DP DS PP PS <<< "${dry}"
# the practice file holds X4 and X3 practice parts; the scorer takes the first n allowed items of each filtered copy
python - "${PP}" "${PS}" "${R2}/items/smoke" <<'PY'
import hashlib, json, sys
from pathlib import Path
src, sha, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
assert hashlib.sha256(src.read_bytes()).hexdigest() == sha, "practice file hash"
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
for part in ("x4_designed", "x3_designed"):
    sel = [r for r in rows if r.get("smoke_part") == part]
    (out / f"practice_{part}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sel))
PY
P4="${R2}/items/smoke/practice_x4_designed.jsonl"; P3="${R2}/items/smoke/practice_x3_designed.jsonl"
S4=$(sha256sum "${P4}" | cut -d' ' -f1); S3=$(sha256sum "${P3}" | cut -d' ' -f1)
SM=(--items "${DP}" --items-sha "${DS}" --n "${SMOKE_N_DRY}" --items "${P4}" --items-sha "${S4}" --n "${SMOKE_N_PRACTICE_X4}"
    --items "${P3}" --items-sha "${S3}" --n "${SMOKE_N_PRACTICE_X3}")
rc=0
for m in ${X34V2_MODELS_ALL}; do
  python -m wf.research.x34v2.score smoke --model "${m}" "${SM[@]}" --manifest "${R2}/manifests/dry.json" --out-root "${R2}" || rc=1
done
python -m wf.research.x34v2.score smoke-gate --root "${R2}" "${SM[@]}" --models ${X34V2_MODELS_ALL} \
  --out "${R2}/gates/smoke_gate.json" --commit "${X34V2_COMMIT}" || rc=1
echo "=== X34v2 smoke END $(date) rc=${rc} ==="
exit ${rc}
