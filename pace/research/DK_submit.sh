#!/bin/bash
# DK chain (CPU only, 3 queue slots): base scoring and W6 extraction in parallel, then the analysis (afterany).
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/DK/code
mkdir -p ../logs ../out
B=$(sbatch --parsable pace/research/DK_base.sbatch)
W=$(sbatch --parsable pace/research/DK_w6.sbatch)
A=$(sbatch --parsable --dependency=afterany:$B:$W pace/research/DK_analysis.sbatch)
echo "DK-base $B  DK-w6 $W  DK-an $A (afterany:$B:$W)" | tee -a ../JOBS
