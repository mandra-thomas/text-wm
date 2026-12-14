#!/bin/bash
#SBATCH --job-name=X-Np
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=5:30:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/X_Np_%j.out
#SBATCH --error=logs/X_Np_%j.err
#
# N' runs (entries_P2_P3_P4_Np.md, entry N'): NP_SEEDS="1:2:3". Workstream A's frozen training code with one added
# arm (Np), run from this checkout. A's inputs (trajectory pools, data/, items/, hp.json) are read from A's directory
# and never written; every output goes to X/nprime/runs/Np_s<k>. A run with competence.json is skipped; a partial run
# resumes from its last saved state.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/train
export A_OUT=/storage/ice1/2/1/gmat3/research/A   # read-only inputs
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
       TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=/storage/ice1/2/1/gmat3/research/X/nprime/runs
mkdir -p "${OUT}" logs
activate_serve
python -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== Np [${NP_SEEDS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
[[ "$(git status --porcelain | wc -l)" == "0" ]] || { echo "dirty tree: refused"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in ${NP_SEEDS//:/ }; do
  d="${OUT}/Np_s${k}"
  if [[ -f "${d}/competence.json" ]]; then echo "Np:${k} already done"; continue; fi
  resume=""; [[ -d "${d}" ]] && resume="--resume"
  python -m wf.research.train_wm --arm Np --seed "${k}" --out "${d}" ${resume}
done
echo "=== Np END $(date) ==="
