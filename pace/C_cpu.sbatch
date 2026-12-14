#!/bin/bash
#SBATCH --job-name=C-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --partition=coc-cpu
#SBATCH --output=logs/C_cpu_%j.out
#SBATCH --error=logs/C_cpu_%j.err
# Workstream C CPU steps in the serve2 stack: C_STEP = aggregate (lineage gate files) | analysis (metrics) |
# gates_analysis (gate-phase metrics only); several separated by colons run in order.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
activate_serve
C_ROOT=/storage/ice1/2/1/gmat3/research/C
echo "=== C cpu ${C_STEP:?set C_STEP} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
for STEP in ${C_STEP//:/ }; do  # several steps separated by colons, in order
case "${STEP}" in
  aggregate) python scripts/research/C_gate_aggregate.py --out-root "${C_ROOT}" ;;
  aggregate_D2) python scripts/research/C_gate_aggregate.py --out-root "${C_ROOT}" --rule D2 ;;
  gates_analysis_D2) python scripts/research/C_ladder_analysis.py --out-root "${C_ROOT}" --gates-only --gate-rule D2 \
                    --metrics "${C_ROOT}/metrics/C_gates_metrics_D2.json" ;;
  analysis_D2) python scripts/research/C_ladder_analysis.py --out-root "${C_ROOT}" --gate-rule D2 \
              --metrics "${C_ROOT}/metrics/C_ladder_metrics_D2.json" ;;
  gates_analysis) python scripts/research/C_ladder_analysis.py --out-root "${C_ROOT}" --gates-only \
                    --metrics "${C_ROOT}/metrics/C_gates_metrics.json" ;;
  analysis) python scripts/research/C_ladder_analysis.py --out-root "${C_ROOT}" \
              --metrics "${C_ROOT}/metrics/C_ladder_metrics.json" ;;
  *) echo "unknown step ${STEP}"; exit 1 ;;
esac
done
echo "=== C cpu END $(date) ==="
