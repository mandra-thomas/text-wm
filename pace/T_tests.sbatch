#!/bin/bash
#SBATCH --job-name=T-tests
#SBATCH --no-requeue
#SBATCH --nice=300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --output=logs/T_tests_%j.out
#SBATCH --error=logs/T_tests_%j.err
#
# Study T's CPU tests (no model), in a node-local environment; a nonzero exit means a failing or skipped-by-error test.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
W="/tmp/wf_Ttests_${SLURM_JOB_ID}"
trap 'rm -rf "${W}"' EXIT
mkdir -p "${W}" logs
export UV_CACHE_DIR="${W}/uv" UV_PYTHON_INSTALL_DIR="${W}/py" XDG_CACHE_HOME="${W}/cache" PYTHONPATH="$PWD" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 T_X2_ITEMS=/storage/ice1/2/1/gmat3/research/X2/items
~/.local/bin/uv venv -q -p 3.11 "${W}/env"
VIRTUAL_ENV="${W}/env" ~/.local/bin/uv pip install -q pytest pytest-xdist numpy pyyaml scipy requests
echo "=== T tests START $(date) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
"${W}/env/bin/python" -m pytest -q -n 4 -rs -p no:cacheprovider tests/test_T.py
echo "=== T tests END $(date) ==="
