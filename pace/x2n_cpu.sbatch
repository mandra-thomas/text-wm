#!/bin/bash
#SBATCH --job-name=X2N-cpu
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/X2N_cpu_%j.out
#SBATCH --error=logs/X2N_cpu_%j.err
#
# X2N CPU steps (notes/research/x2n_name_design.md). Submit with --nice=1000.
#   X2N_MODE=check       dry run: token counts, X and Z positions, prompt lengths per tokenizer (no model loaded)
#   X2N_MODE=smoke-gate  scripts/research/x2n_smoke_readout.py -> gates/smoke_gate.json (exact counts)
#   X2N_MODE=analyse     wf.research.x2n.analysis -> analysis/metrics.json
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
export HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
R=/storage/ice1/2/1/gmat3/research/X2N
M="${X2N_MODELS:-qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct}"
mkdir -p "${R}/gates" "${R}/analysis" logs
echo "=== X2N ${X2N_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
activate_serve
case "${X2N_MODE}" in
  check) python -m wf.research.x2n.check_tokens --items-dir "${R}/items" --out "${R}/check_tokens.json" ;;
  smoke-gate) python scripts/research/x2n_smoke_readout.py --root "${R}" --limit "${X2N_LIMIT:-10}" --models "${M}" --gate "${R}/gates/smoke_gate.json" ;;
  analyse) python -m wf.research.x2n.analysis --root "${R}" --items-dir "${R}/items" --out "${R}/analysis/metrics.json" \
             --pools notes/research/x2n_name_pools.json --check-tokens "${R}/check_tokens.json" \
             --x2-root /storage/ice1/2/1/gmat3/research/X2/textworld ;;
  *) echo "unknown X2N_MODE ${X2N_MODE}" >&2; exit 2 ;;
esac
echo "=== X2N ${X2N_MODE} END $(date) ==="
