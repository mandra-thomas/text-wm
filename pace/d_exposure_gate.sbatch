#!/bin/bash
#SBATCH --job-name=D-gate
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# Workstream D exposure gate (wf/d_exposure.py, run_d_gate): reads every labelling shard and writes gate.json
# ("pass": true|false with the measured values) that every scoring job reads. With unfinished labels it writes a
# failing gate. CPU only, minutes.
#SBATCH --time=0:30:00
#SBATCH --partition=coc-cpu
#SBATCH --output=logs/D_gate_%j.out
#SBATCH --error=logs/D_gate_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
RUN="${DX_RUN:?set DX_RUN to d_exposure_gate or d_exposure_gate_smoke}"
case "${RUN}" in
  d_exposure_gate|d_exposure_gate_smoke) ;;
  *) echo "ERROR: DX_RUN must be a d_exposure_gate run, not ${RUN}" >&2; exit 2 ;;
esac
echo "=== ${RUN} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
run_wf "${RUN}"
cat "${RUNS_DIR}/${RUN}/gate.json" || true
echo "=== ${RUN} END $(date) ==="
