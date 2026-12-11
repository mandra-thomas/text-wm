#!/bin/bash
# F3b: one GPU job (55 minutes at most) and the report, from the ICE checkout at the freeze tag. Reserve in the ledger first.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/F3/code_f3b
mkdir -p logs
G=$(sbatch --parsable --export=ALL --nice=0 pace/research/F3b_gpu.sbatch)
A=$(sbatch --parsable --export=ALL --nice=0 --dependency=afterany:${G} pace/research/F3b_cpu.sbatch)
echo "gpu ${G} analysis ${A}"
