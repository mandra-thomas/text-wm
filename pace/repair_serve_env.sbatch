#!/bin/bash
#SBATCH --job-name=wf-serve-fix
#SBATCH --no-requeue
#SBATCH --partition=coc-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/serve_repair_%j.out
#SBATCH --error=logs/serve_repair_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
activate_serve

python -m pip install --no-cache-dir --no-deps --force-reinstall \
  "transformers==4.51.3" \
  "tokenizers==0.21.4" \
  "huggingface-hub==0.30.2"

python - <<'PY'
import huggingface_hub
import tokenizers
import transformers
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

assert transformers.__version__ == "4.51.3", transformers.__version__
assert tokenizers.__version__ == "0.21.4", tokenizers.__version__
assert huggingface_hub.__version__ == "0.30.2", huggingface_hub.__version__
assert hasattr(Qwen2Tokenizer, "all_special_tokens_extended")
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("huggingface_hub", huggingface_hub.__version__)
print("Qwen2Tokenizer all_special_tokens_extended: OK")
PY
