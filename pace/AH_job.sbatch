#!/bin/bash
#SBATCH --job-name=AH
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/AH_%j.out
#SBATCH --error=logs/AH_%j.err
#
# Agent-harm jobs (notes/research/agent_harm_design.md). One script for every GPU stage; the stage is the cli command:
#   AH_CMD=loop          AH_ARGS="--out ... --split ... --arms ... --model ... --shard i/n [--calib ...] [--require ...]"
#                        starts vLLM (the policy, half the GPU) and the ALFWorld server; the world model is loaded in
#                        the Python process. The ALFWorld server leaks memory on every reset, so the run stops after
#                        AH_GAMES_PER_SERVER games (exit 3), the server restarts and the run resumes from its saved games.
#   AH_CMD=offline-score AH_ARGS="--model ... --run S=D ... --out ... --shard i/n"   (no servers)
# Every job: L40S only (the cli refuses another type), the serve stack, run_meta with commit, GPU, packages, inputs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
AH_ROOT="${AH_ROOT:-/storage/ice1/2/1/gmat3/research/AH}"
CMD="${AH_CMD:?set AH_CMD}"
echo "=== AH ${CMD} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
echo "args: ${AH_ARGS:-}"
if [[ -n "${AH_COMMIT:-}" && "$(git rev-parse HEAD)" != "${AH_COMMIT}" ]]; then
  echo "ERROR: checkout is at $(git rev-parse HEAD), the job was submitted for ${AH_COMMIT} (D-AH2)" >&2; exit 2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
cleanup() { stop_vllm || true; stop_alfworld_server || true; }
trap cleanup EXIT
activate_serve
if [[ "${CMD}" == "loop" ]]; then
  export VLLM_EXTRA_ARGS="--generation-config vllm --gpu-memory-utilization 0.50"
  start_vllm
  python -c "import vllm; print('vllm', vllm.__version__)" || true
  rc=3
  retries=0
  while [[ "${rc}" == "3" || "${rc}" == "4" ]]; do
    if [[ "${rc}" == "4" ]]; then
      retries=$((retries + 1))
      if (( retries > 3 )); then echo "server errors three times in a row: giving up (D-AH3)" >&2; break; fi
      ensure_vllm || { stop_vllm || true; start_vllm; }
    fi
    start_alfworld_server
    set +e
    # shellcheck disable=SC2086
    python -m wf.agent_harm.cli loop --root "${AH_ROOT}" ${AH_ARGS} --max-new-games "${AH_GAMES_PER_SERVER:-10}"
    rc=$?
    set -e
    [[ "${rc}" == "3" ]] && retries=0
    stop_alfworld_server || true
  done
else
  set +e
  # shellcheck disable=SC2086
  python -m wf.agent_harm.cli "${CMD}" --root "${AH_ROOT}" ${AH_ARGS}
  rc=$?
  set -e
fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
echo "=== AH ${CMD} END $(date) rc=${rc} ==="
exit "${rc}"
