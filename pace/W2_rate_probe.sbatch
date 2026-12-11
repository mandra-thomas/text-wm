#!/bin/bash
#SBATCH --job-name=W2-rateprobe
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2/logs/W2_rate_probe_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2/logs/W2_rate_probe_%j.err
# W2 pre-freeze engineering rate probe: throughput and memory only, no score is read (scripts/research/W2_rate_probe.py).
set -euo pipefail
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/storage/ice1/2/1/gmat3/research/A2/code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
$PY -c 'import torch, transformers, peft; print("stack", torch.__version__, transformers.__version__, peft.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv || true
$PY /storage/ice1/2/1/gmat3/research/W2/probe/W2_rate_probe.py /storage/ice1/2/1/gmat3/research/W2/probe/rate_probe.json
