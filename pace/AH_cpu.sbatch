#!/bin/bash
#SBATCH --job-name=AH-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --partition=ice-cpu,coc-cpu
#SBATCH --output=logs/AH_cpu_%j.out
#SBATCH --error=logs/AH_cpu_%j.err
# Agent-harm CPU steps (gates, label and cache checks, analysis): AH_CMD is a wf.agent_harm.cli command, or "analysis"
# for scripts/research/AH_analysis.py. Commands that need ALFWorld (cache-check, label-check) start its server.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
AH_ROOT="${AH_ROOT:-/storage/ice1/2/1/gmat3/research/AH}"
CMD="${AH_CMD:?set AH_CMD}"
echo "=== AH-cpu ${CMD} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ==="
if [[ -n "${AH_COMMIT:-}" && "$(git rev-parse HEAD)" != "${AH_COMMIT}" ]]; then
  echo "ERROR: checkout is at $(git rev-parse HEAD), the job was submitted for ${AH_COMMIT} (D-AH3)" >&2; exit 2
fi
activate_serve
trap 'stop_alfworld_server || true' EXIT
case "${CMD}" in
  cache-check|label-check) start_alfworld_server ;;
esac
# shellcheck disable=SC2086
if [[ "${CMD}" == "stage2-auto" ]]; then
  bash pace/AH_stage2_auto.sh
elif [[ "${CMD}" == "analysis" ]]; then
  python scripts/research/AH_analysis.py --root "${AH_ROOT}" ${AH_ARGS}
else
  python -m wf.agent_harm.cli "${CMD}" --root "${AH_ROOT}" ${AH_ARGS}
fi
echo "=== AH-cpu ${CMD} END $(date) ==="
