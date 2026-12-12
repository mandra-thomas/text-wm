#!/bin/bash
#SBATCH --job-name=W8LM-fp32diag
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
# Deviation W8LM-D1 diagnostic: the scorer agreement in fp32 for Qwen3-8B (scripts/research/w8lm_fp32_agreement.py).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8LM
CODE=$ROOT/code
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=false
cd "$CODE"
echo "commit $(git rev-parse HEAD) host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
mkdir -p "$ROOT/diag_D1"
"$PY" scripts/research/w8lm_fp32_agreement.py --run "$ROOT/run1" --probes /storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl \
    --model qwen3-8b --out "$ROOT/diag_D1/fp32_agreement_qwen3-8b.json"
echo "done $(date)"
