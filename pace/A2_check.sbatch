#!/bin/bash
#SBATCH --job-name=A2-check
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/A2_check_%j.out
#SBATCH --error=logs/A2_check_%j.err
#
# Workstream A2 (notes/research/A2_second_backbone_design.md, section 5, step 1): the A2 unit tests and the CPU
# tokenizer/render/length checks of the second backbone on A's frozen inputs. With A2_GATE=1 the check writes
# $A_OUT/gates/data_gate.json (the only job that writes it); without, it writes only data/A2_check.json.
#   sbatch --export=ALL,A_BACKBONE=olmo2-7b,A_OUT=<A2 dir>,A_SRC=<A dir>[,A2_GATE=1] pace/A2_check.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
# A2 tree and backbone, after pace.env (which _common.sh sources) has had its say (review S1)
[[ "${A_OUT:-}" == "/storage/ice1/2/1/gmat3/research/A2" ]] || { echo "A_OUT=${A_OUT:-} is not A2's tree; refusing"; exit 1; }
[[ "${A_BACKBONE:-}" == "olmo2-7b" ]] || { echo "A_BACKBONE=${A_BACKBONE:-} is not olmo2-7b; refusing"; exit 1; }
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
echo "=== A2_check START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) backbone=${A_BACKBONE:?} A_OUT=${A_OUT:?} ==="
python -m pytest -q tests/test_research_a2.py
python scripts/research/A2_check.py --a-src "${A_SRC:?}" ${A2_GATE:+--gate}
echo "=== A2_check END $(date) ==="
