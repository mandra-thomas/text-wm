#!/bin/bash
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --job-name=build-serve2
#SBATCH --output=/storage/ice1/2/1/gmat3/envs/logs/build_%j.out
# Second scoring environment (2026-11-20) for models that need transformers >= 5 (Gemma 4, Ministral 3) or >= 4.57
# (Qwen3.5, OLMo 3). The first environment (text-wm/.envs/serve, transformers 4.51.3) is left untouched so earlier
# results keep their software.
set -euo pipefail
E=/storage/ice1/2/1/gmat3/envs/serve2
export UV_CACHE_DIR=/storage/ice1/2/1/gmat3/envs/uvcache
module load python/3.11.9 2>/dev/null || true
~/.local/bin/uv venv --python 3.11 "$E"
source "$E/bin/activate"
~/.local/bin/uv pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
~/.local/bin/uv pip install "transformers==5.23.0" accelerate safetensors sentencepiece protobuf tiktoken mistral-common numpy scipy pyyaml jinja2 pillow huggingface_hub pytest
python -c "import torch, transformers; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"transformers\", transformers.__version__)"
~/.local/bin/uv pip freeze > /storage/ice1/2/1/gmat3/envs/serve2_freeze.txt
rm -rf "$UV_CACHE_DIR"
du -sh "$E"
