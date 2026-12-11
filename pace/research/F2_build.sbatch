#!/bin/bash
#SBATCH --job-name=F2-build
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#
# Builds F2's items on an ICE CPU node (TextWorld 1.8.0 in F2/twenv) into F2/items, with the compile cache on the node's
# local disk. No model is loaded. F2_OUT (default: items) is the output folder under F2/.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/F2
cd "${ROOT}/code"
[[ ! -e "${ROOT}/${F2_OUT:-items}/f2_raw.jsonl" ]] || { echo "${F2_OUT:-items} already holds a build: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
echo "=== F2 build START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
PYTHONPATH=${ROOT}/code "${ROOT}/twenv/bin/python" -W ignore -m wf.research.f2.items --n-worlds 480 \
  --cache "${TMPDIR:-/tmp}/f2cache_${SLURM_JOB_ID}" --out-dir "${ROOT}/${F2_OUT:-items}" --workers 16
rm -rf "${TMPDIR:-/tmp}/f2cache_${SLURM_JOB_ID}"
echo "=== F2 build END $(date) ==="
