#!/bin/bash
#SBATCH --job-name=W8b-lm
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-a100|gpu-h100|gpu-h200)
# W8b closed loop: the 15 B adapters, with and without the task line, on fresh episodes (W8b design). Does nothing unless gate.json passes at
# this commit. Each run in the list is saved when it finishes; a rerun skips finished runs.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
BR=/storage/ice1/2/1/gmat3/research/B
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=true
cd "$CODE"
HEAD=$(git rev-parse HEAD)
echo "RUN=$RUN commit $HEAD host $(hostname) $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
if ! "$PY" -c "import json,sys; g=json.load(open('$RUN/gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
  echo "gate.json absent, not passing, or from another commit: no work done"; exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
"$PY" -m wf.research.w8b.loop --prep "$RUN/prep" --out "$RUN/lm" --runlist "$CODE/pace/research/W8b_runlist.txt" \
    --b-runs "$BR/runs/OLMo-2-0425-1B/LR9" --probes "$BR/probes/probes.jsonl" --base "$BPATH" \
    --adapter-sha "$CODE/pace/research/W8_adapter_sha256.txt" --n-check 300 --device cuda --dtype bf16 --bs 64
echo "done $(date)"
