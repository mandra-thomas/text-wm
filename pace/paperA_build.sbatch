#!/bin/bash
#SBATCH --job-name=PA67-build
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --partition=ice-cpu
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PA67/logs/build_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PA67/logs/build_%j.err
#
# Study 6 items on the real AgentGym ALFWorld server (alfworld 0.3.3): practice partition (16 train games), then the
# evaluation partition (all 197 valid_train games in the seeded order), then the data gate. The server leaks memory
# per reset, so it is restarted every PA_MAX_GAMES games (exit 3 = resume). Resumable: rerun the same job.
source "${PA_CODE:-/storage/ice1/2/1/gmat3/research/PA67/code}/pace/paperA_env.sh"
activate_serve
python -c 'import requests' || { echo "serve2 python lacks requests"; exit 1; }
cleanup() { stop_alfworld_server || true; }
trap cleanup EXIT
for part in practice eval; do
  [[ -f "${PA_ROOT}/items/BUILD_DONE_${part}" ]] && { echo "${part} already built"; continue; }
  while true; do
    start_alfworld_server
    set +e
    python -m wf.paperA.build build --partition "${part}" --out-dir "${PA_ROOT}/items" --max-games "${PA_MAX_GAMES:-25}"
    rc=$?
    set -e
    stop_alfworld_server || true
    [[ ${rc} -eq 3 ]] && continue
    break
  done
  [[ ${rc} -eq 0 ]] || { echo "build ${part} failed rc=${rc}"; exit ${rc}; }
done
python -m wf.paperA.build gate --out-dir "${PA_ROOT}/items"
echo "=== PA67 build END $(date) ==="
