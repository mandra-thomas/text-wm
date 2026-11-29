#!/bin/bash
#SBATCH --job-name=wf-alfdata
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --partition=coc-cpu
#SBATCH --output=logs/alfworld_setup_%j.out
#SBATCH --error=logs/alfworld_setup_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"

if [[ ! -x "${SERVE_ENV}/bin/python" ]]; then
  echo "ERROR: serve environment missing at ${SERVE_ENV}; install .[study,serve] first." >&2
  exit 2
fi
if [[ "${ALFWORLD_DATA}" != "${WORD2WORLD_ROOT}/data/alfworld" ]]; then
  echo "ERROR: ALFWORLD_DATA must be ${WORD2WORLD_ROOT}/data/alfworld for this setup." >&2
  exit 2
fi
if [[ -e "${WORD2WORLD_ROOT}/uv_alfworld" && ! -x "${WORD2WORLD_ROOT}/uv_alfworld/bin/python" ]]; then
  echo "ERROR: uv_alfworld exists without a Python interpreter at ${WORD2WORLD_ROOT}/uv_alfworld; refusing to overwrite it." >&2
  exit 2
fi

echo "=== restore ALFWorld data under project storage ==="
snapshot="$("${SERVE_ENV}/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "X1AOX1A/LLMasWorldModels",
    repo_type="dataset",
    revision="ff6ae2b924d1a49e4b89825913887f2ea96cb282",
))
PY
)"
echo "Dataset snapshot: ${snapshot}"
mkdir -p "${WORD2WORLD_ROOT}/data/init_contexts/alfworld"
for file in \
  alfworld.zip \
  init_contexts/alfworld/wm_instruct_train.json \
  init_contexts/alfworld/wm_instruct_valid_seen.json \
  init_contexts/alfworld/wm_instruct_valid_unseen.json; do
  if [[ ! -f "${snapshot}/${file}" ]]; then
    echo "ERROR: expected dataset file missing: ${snapshot}/${file}" >&2
    exit 2
  fi
  cp -Ln "${snapshot}/${file}" "${WORD2WORLD_ROOT}/data/${file}"
done
archive="${WORD2WORLD_ROOT}/data/alfworld.zip"
if [[ ! -f "${archive}" ]]; then
  echo "ERROR: ALFWorld archive missing from dataset snapshot: ${archive}" >&2
  exit 2
fi
unzip -n -q "${archive}" -d "${WORD2WORLD_ROOT}/data"
if [[ ! -d "${ALFWORLD_DATA}/json_2.1.1/valid_unseen" ]]; then
  echo "ERROR: expected valid_unseen data missing under ${ALFWORLD_DATA}" >&2
  exit 2
fi

echo "=== install ALFWorld server packages ==="
export PATH="${HOME}/.local/bin:${PATH}"
command -v uv >/dev/null 2>&1 || {
  echo "ERROR: uv is not installed; install uv in the project setup before submitting this job." >&2
  exit 2
}
if [[ ! -x "${WORD2WORLD_ROOT}/uv_alfworld/bin/python" ]]; then
  uv venv "${WORD2WORLD_ROOT}/uv_alfworld" --python 3.11
fi
# shellcheck disable=SC1091
source "${WORD2WORLD_ROOT}/uv_alfworld/bin/activate"
export UV_LINK_MODE=copy
uv pip install --upgrade pip
uv pip install --only-binary=:all: blis || uv pip install blis
uv pip install "alfworld==0.3.3"
uv pip uninstall -y opencv-python || true
(cd "${WORD2WORLD_ROOT}/AgentGym/agentenv-alfworld" && uv pip install -e .)
uv pip install --reinstall-package opencv-python-headless "opencv-python-headless==5.1.0.95"
if ! "${WORD2WORLD_ROOT}/uv_alfworld/bin/python" -c 'from sympy import S' >/dev/null 2>&1; then
  echo "Repairing incomplete SymPy installation used by torch."
  uv pip install --reinstall-package sympy "sympy==1.14.0"
fi
python - "${WORD2WORLD_ROOT}/AgentGym/agentenv-alfworld/agentenv_alfworld/env_wrapper.py" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
old = 'os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/.cache/alfworld")'
new = 'os.environ.setdefault("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))'
if old in source:
    source = source.replace(old, new, 1)
    path.write_text(source)
elif new not in source:
    raise SystemExit(f"ERROR: cannot identify AgentGym ALFWORLD_DATA default in {path}")
print(f"AgentGym preserves configured ALFWORLD_DATA: {path}")
PY

if [[ ! -f "${WORD2WORLD_ROOT}/AgentGym/agentenv-alfworld/configs/mappings_valid_unseen.json" ]]; then
  echo "ERROR: AgentGym valid_unseen mapping missing under ${WORD2WORLD_ROOT}" >&2
  exit 2
fi
"${WORD2WORLD_ROOT}/uv_alfworld/bin/python" - <<'PY'
from importlib.metadata import version
import agentenv_alfworld
import cv2
from sympy import S

assert version("alfworld") == "0.3.3"
assert S is not None
print("opencv-python-headless", cv2.__version__)
print("alfworld", version("alfworld"))
print("AgentGym ALFWorld server import: OK")
PY
echo "=== ALFWorld setup complete at ${ALFWORLD_DATA} ==="
