#!/bin/bash
#SBATCH --job-name=X1-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --partition=ice-cpu
#SBATCH --output=logs/X1_cpu_%j.out
#SBATCH --error=logs/X1_cpu_%j.err
#
# X1 CPU steps (notes/research/x1_design.md).
#   X1_MODE=build    twins from RQ2's failures on the original AgentGym ALFWorld server (alfworld 0.3.3); the server
#                    leaks memory per reset, so it is restarted every X1_MAX_ITEMS items and the build resumes.
#   X1_MODE=analyse  reads every score file under ${X1_ROOT}/runs and writes ${X1_ROOT}/analysis/metrics.json.
# The build is the only writer of items/; scoring jobs read the items file by its sha256.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export WORD2WORLD_ROOT=/storage/ice1/2/1/gmat3/text-wm/third_party/Word2World
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
X1_ROOT=/storage/ice1/2/1/gmat3/research/X/x1
RQ12=/storage/ice1/2/1/gmat3/text-wm-fix11/runs
mkdir -p "${X1_ROOT}/items" "${X1_ROOT}/analysis" logs
echo "=== X1 ${X1_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
activate_serve
case "${X1_MODE}" in
  build)
    cleanup() { stop_alfworld_server || true; }
    trap cleanup EXIT
    while true; do
      start_alfworld_server
      set +e
      python -m wf.research.x1 build --transitions "${RQ12}"/rq12_transitions_s{0,1,2}/transitions.jsonl \
        --out-dir "${X1_ROOT}/items" --max-items "${X1_MAX_ITEMS:-60}"
      rc=$?
      set -e
      stop_alfworld_server || true
      [[ ${rc} -eq 3 ]] && continue
      break
    done
    [[ ${rc} -eq 0 ]] && sha256sum "${X1_ROOT}/items/items_x1.jsonl" | cut -d' ' -f1 > "${X1_ROOT}/items/items_x1.sha256"
    exit ${rc}
    ;;
  build-mfail)  # deviation X1-D2: one mention-matched failure per pair, written to items_x1_v2
    cleanup() { stop_alfworld_server || true; }
    trap cleanup EXIT
    SHA1=$(cat "${X1_ROOT}/items/items_x1.sha256")
    while true; do
      start_alfworld_server
      set +e
      python -m wf.research.x1 build-mfail --items "${X1_ROOT}/items/items_x1.jsonl" --items-sha "${SHA1}" \
        --out-dir "${X1_ROOT}/items" --max-items "${X1_MAX_ITEMS:-60}"
      rc=$?
      set -e
      stop_alfworld_server || true
      [[ ${rc} -eq 3 ]] && continue
      break
    done
    [[ ${rc} -eq 0 ]] && sha256sum "${X1_ROOT}/items/items_x1_v2.jsonl" | cut -d' ' -f1 > "${X1_ROOT}/items/items_x1_v2.sha256"
    exit ${rc}
    ;;
  smoke-gate)  # deviation X1-D3: single writer of gates/smoke_gate.json
    SHA=$(cat "${X1_ROOT}/items/items_x1_v2.sha256")
    python scripts/research/x1_smoke_readout.py "${X1_ROOT}" --gate "${X1_ROOT}/gates/smoke_gate.json" \
      --items "${X1_ROOT}/items/items_x1_v2.jsonl" --items-sha "${SHA}" --limit "${X1_LIMIT:-10}" \
      --expect-chat "${X1_EXPECT_CHAT:?}" --expect-tx "${X1_EXPECT_TX:?}"
    ;;
  analyse)
    SHA=$(cat "${X1_ROOT}/items/items_x1_v2.sha256")
    python -m wf.research.x1 analyse --items "${X1_ROOT}/items/items_x1_v2.jsonl" --items-sha "${SHA}" \
      --out-root "${X1_ROOT}" --out "${X1_ROOT}/analysis/metrics.json"
    ;;
  *) echo "unknown X1_MODE ${X1_MODE}" >&2; exit 2 ;;
esac
echo "=== X1 ${X1_MODE} END $(date) ==="
