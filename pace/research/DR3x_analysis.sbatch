#!/bin/bash
#SBATCH --job-name=DR3x-analysis
#SBATCH --no-requeue
#SBATCH -p ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
# DR3x analysis (CPU; notes/research/DR3x_design.md, appendix A; WITHDRAWN after review). Chained afterany on the GPU job. It refuses (exit 3,
# nothing computed) unless DRIVER_END records "complete" or "time budget". NOT SUBMITTED: proposal only.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3x
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep -q '^research-DR3x-design-frozen-' || { echo "not at a DR3x freeze tag"; exit 3; }
[[ -f "$R/analysis/SHA256SUMS" ]] && { echo "a report exists; move analysis/ aside to re-analyse"; exit 0; }
EXP=(); [[ -f "$R/exposure/DR3x_exposure.json" ]] && EXP=(--exposure "$R/exposure/DR3x_exposure.json")
"$PY" scripts/research/DR3x_analysis.py analyse "$R" "$R/probes/probes_DR3x.jsonl" "$R/analysis" \
    --retrain "$R/gates/retrain.json" "${EXP[@]+"${EXP[@]}"}"
