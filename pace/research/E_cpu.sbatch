#!/bin/bash
#SBATCH --job-name=E-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --output=logs/E_cpu_%j.out
#SBATCH --error=logs/E_cpu_%j.err
#
# Workstream E CPU steps (notes/research/E_mechanism_design.md):
#   E_STEP=build     build the frozen item file from the archived RQ2 transitions and check its sha256
#   E_STEP=analysis  run scripts/research/E_analysis.py on the finished full and floor files
#   sbatch -A coc -q coc-ice --export=ALL,E_STEP=build pace/research/E_cpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
E_ROOT=/storage/ice1/2/1/gmat3/research/E
ITEMS_SHA=9effcf378640f9ef853121880636315a808176391c4e3d824e5542ec6e605b3c
activate_serve
echo "=== E ${E_STEP:?} START $(date) commit=$(git rev-parse HEAD) clean=$([[ -z $(git status --porcelain) ]] && echo yes || echo no) ==="
case "${E_STEP}" in
  build)
    RUNS_DIR=/storage/ice1/2/1/gmat3/text-wm-lexsem/runs python scripts/research/E_build_items.py \
      --out "${E_ROOT}/inputs/items_E.jsonl"
    got=$(sha256sum "${E_ROOT}/inputs/items_E.jsonl" | cut -d' ' -f1)
    [[ "${got}" == "${ITEMS_SHA}" ]] || { echo "item file sha256 ${got} != frozen ${ITEMS_SHA}" >&2; exit 3; }
    echo "item file matches the frozen sha256"
    ;;
  analysis)
    mkdir -p "${E_ROOT}/analysis"
    python scripts/research/E_analysis.py --root "${E_ROOT}" --items "${E_ROOT}/inputs/items_E.jsonl" \
      --items-sha "${ITEMS_SHA}" --lexsem-dir /storage/ice1/2/1/gmat3/text-wm-lexsem/runs/lexsem \
      --tag research-E-design-frozen-2026-12-04 --out "${E_ROOT}/analysis/metrics.json"
    ;;
  *) echo "unknown E_STEP ${E_STEP}" >&2; exit 2 ;;
esac
echo "=== E ${E_STEP} END $(date) ==="
