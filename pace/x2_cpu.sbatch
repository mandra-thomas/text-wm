#!/bin/bash
#SBATCH --job-name=X2-cpu
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/X2_cpu_%j.out
#SBATCH --error=logs/X2_cpu_%j.err
#
# X2 CPU steps (notes/research/x2_design.md). Submit with --nice=1000.
#   X2_MODE=alfworld-set  the ALFWorld comparison set from A's S episodes (AgentGym server, restarted every
#                          X2_MAX_ITEMS items; resumable); writes items/items_x2_alfworld.jsonl and its sha256
#   X2_MODE=smoke-gate    one gate per environment (X1's readout script), single writer of gates/smoke_gate_<env>.json
#   X2_MODE=analyse       wf.research.x2.analysis -> analysis/metrics.json
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export WORD2WORLD_ROOT=/storage/ice1/2/1/gmat3/text-wm/third_party/Word2World
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
X2_ROOT=/storage/ice1/2/1/gmat3/research/X2
mkdir -p "${X2_ROOT}/items" "${X2_ROOT}/gates" "${X2_ROOT}/analysis" logs
echo "=== X2 ${X2_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
activate_serve
case "${X2_MODE}" in
  alfworld-set)
    cleanup() { stop_alfworld_server || true; }
    trap cleanup EXIT
    while true; do
      start_alfworld_server
      set +e
      python -m wf.research.x2.alfworld_set --traj /storage/ice1/2/1/gmat3/research/A/traj/valid_unseen \
        --out-dir "${X2_ROOT}/items" --max-items "${X2_MAX_ITEMS:-60}" --band-share "${X2_ROOT}/items/tw_band_share.json"
      rc=$?
      set -e
      stop_alfworld_server || true
      [[ ${rc} -eq 3 ]] && continue
      break
    done
    [[ ${rc} -eq 0 ]] && sha256sum "${X2_ROOT}/items/items_x2_alfworld.jsonl" | cut -d' ' -f1 > "${X2_ROOT}/items/items_x2_alfworld.sha256"
    exit ${rc}
    ;;
  smoke-gate)
    for env in textworld alfworld; do
      SHA=$(cat "${X2_ROOT}/items/items_x2_${env}.sha256")
      python scripts/research/x2_smoke_readout.py "${X2_ROOT}/${env}" --gate "${X2_ROOT}/gates/smoke_gate_${env}.json" \
        --items "${X2_ROOT}/items/items_x2_${env}.jsonl" --items-sha "${SHA}" --limit "${X2_LIMIT:-10}" \
        --expect-chat "${X2_EXPECT_CHAT:?}"
    done
    ;;
  analyse)
    python -m wf.research.x2.analysis --tw-items "${X2_ROOT}/items/items_x2_textworld.jsonl" \
      --tw-sha "$(cat "${X2_ROOT}/items/items_x2_textworld.sha256")" \
      --alf-items "${X2_ROOT}/items/items_x2_alfworld.jsonl" --alf-sha "$(cat "${X2_ROOT}/items/items_x2_alfworld.sha256")" \
      --out-root "${X2_ROOT}" --out "${X2_ROOT}/analysis/metrics.json"
    ;;
  *) echo "unknown X2_MODE ${X2_MODE}" >&2; exit 2 ;;
esac
echo "=== X2 ${X2_MODE} END $(date) ==="
