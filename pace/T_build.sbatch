#!/bin/bash
#SBATCH --job-name=T-build
#SBATCH --no-requeue
#SBATCH --nice=300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=1:30:00
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --output=logs/T_build_%j.out
#SBATCH --error=logs/T_build_%j.err
#
# Study T, cue-balanced TextWorld pairs (wf.research.T.delayed; CPU, no model). TextWorld 1.8.0 is installed in a
# node-local environment that the trap deletes. Each shard's finished worlds are saved on scratch, so a rerun resumes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
W="/tmp/wf_Tbuild_${SLURM_JOB_ID}"
trap 'rm -rf "${W}"' EXIT
mkdir -p "${W}" logs
export UV_CACHE_DIR="${W}/uv" UV_PYTHON_INSTALL_DIR="${W}/py" XDG_CACHE_HOME="${W}/cache" TMPDIR="${W}"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
~/.local/bin/uv venv -q -p 3.11 "${W}/env"
VIRTUAL_ENV="${W}/env" ~/.local/bin/uv pip install -q textworld==1.8.0 numpy pyyaml
OUT=/storage/ice1/2/1/gmat3/research/T/items
mkdir -p "${OUT}"
ITEMS=/storage/ice1/2/1/gmat3/research/X2/items/items_x2_textworld.jsonl
SHA=3c93954c188490f8ef0401aa7c98c9fc889ab89487213b9cc28e7f4a79ece64a
N=8
echo "=== T build START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
B=("${W}/env/bin/python" -m wf.research.T.delayed --x2-items "${ITEMS}" --x2-sha "${SHA}" --cache "${W}/tw" \
   --out "${OUT}/items_T_textworld_delayed.jsonl")
pids=()
for ((i = 0; i < N; i++)); do "${B[@]}" --shard "${i}/${N}" & pids+=($!); done
rc=0
for p in "${pids[@]}"; do wait "${p}" || rc=1; done
[[ ${rc} -eq 0 ]] || { echo "a shard failed"; exit 1; }
"${B[@]}" --assemble "${N}"
echo "=== T build END $(date) ==="
