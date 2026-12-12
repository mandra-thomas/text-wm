#!/bin/bash
#SBATCH --job-name=W8LMb-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
# W8LMb (notes/research/W8LMb_design.md): in one job on one L40S, W8LM's preparation, the smoke of Qwen3-8B with the
# rules-free prompt, W8LM's gate (gate.json), then W8LM's main stage, which does nothing unless gate.json passes at this
# commit. Variables before the command: RUN_DIR=... sbatch --export=ALL ...
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8LM
CODE=$ROOT/code_b
RUN=${RUN_DIR:?RUN_DIR must be set}
PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=false
cd "$CODE"
HEAD=$(git rev-parse HEAD)
echo "W8LMb RUN=$RUN commit $HEAD host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$RUN"
"$PY" -m wf.research.w8lm.prep --out "$RUN/prep"
"$PY" -m wf.research.w8lmb.run smoke --run "$RUN" --probes "$PROBES" --models qwen3-8b --device cuda --bs 32 --budget-min 10
"$PY" -m wf.research.w8lm.gate --run "$RUN" --budget-min 18
"$PY" -m wf.research.w8lmb.run main --run "$RUN" --probes "$PROBES" --budget-min 18 --device cuda --bs 32
echo "done $(date)"
