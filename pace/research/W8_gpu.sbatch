#!/bin/bash
#SBATCH --job-name=W8-lm
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)
# W8 closed loop: B's 1B LR9 adapters driving the planner (design section 6). Does nothing unless gate.json passes.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
B=/storage/ice1/2/1/gmat3/research/B
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache
cd "$CODE"
echo "RUN=$RUN RUNLIST=$RUNLIST commit $(git rev-parse HEAD) host $(hostname) $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
if ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$RUN/gate.json')).get('pass') is True else 1)"; then
  echo "gate.json absent or not passing: no work done"; exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
"$PY" -m wf.research.w8.lm_loop --out "$RUN/lm" --runlist "$RUNLIST" --b-runs "$B/runs/OLMo-2-0425-1B/LR9" \
    --probes "$B/probes/probes.jsonl" --base "$BPATH" \
        --adapter-sha "$CODE/pace/research/W8_adapter_sha256.txt" --n-check 300 --device cuda --dtype bf16 --bs 32
echo "done $(date)"
