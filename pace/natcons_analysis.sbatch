#!/bin/bash
#SBATCH --job-name=natcons-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.err
# CPU analysis (wf/research/natcons/decision.py) of every model folder under runs/${NC_RUN}/; writes
# analysis/${NC_RUN}/decision.json and SHA256SUMS. Gates are computed inside, from blind scores and labels only.
source "${NC_CODE:-/storage/ice1/2/1/gmat3/research/natcons/code}/pace/natcons_env.sh"
RUN="${NC_RUN:?}"
OUT="${NC_ROOT}/analysis/${RUN}"
mkdir -p "${OUT}"
args=()
for d in "${NC_ROOT}/runs/${RUN}"/*/; do m=$(basename "${d}"); args+=(--scores "${m}=${d}"); done
"${PY_SERVE}" -m wf.research.natcons.decision --pops "${NC_POPS:-withlist}" "${args[@]}" --out "${OUT}/decision.json"
(cd "${OUT}" && sha256sum decision.json > SHA256SUMS)
echo "=== END $(date)"
