#!/bin/bash
# Submit W5's chain on ICE from the frozen checkout $R/code (design section 7.4):
#   smoke + gate (GPU) -> rescore (GPU) + train A (GPU) + train B (GPU) -> analysis (CPU, afterany)
# GPU time limits sum to 1.83 GPU-h (cap 2.0); reserve that in the shared ledger BEFORE running this script.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/W5
cd $R/code
mkdir -p $R/logs
A="-A coc -q coc-ice --nice=600"
SM=$(MODE=smoke sbatch --parsable $A -p ice-gpu -t 0:12:00 -J W5-smoke -o $R/logs/smoke_%j.out --export=ALL pace/research/W5_job.sbatch)
RS=$(MODE=rescore RUNLIST=pace/research/W5_runlists/rescore.txt sbatch --parsable $A -p ice-gpu -t 0:30:00 -J W5-rescore \
     -o $R/logs/rescore_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch)
TA=$(MODE=train RUNLIST=pace/research/W5_runlists/trainA.txt sbatch --parsable $A -p ice-gpu -t 0:38:00 -J W5-trainA \
     -o $R/logs/trainA_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch)
TB=$(MODE=train RUNLIST=pace/research/W5_runlists/trainB.txt sbatch --parsable $A -p ice-gpu -t 0:30:00 -J W5-trainB \
     -o $R/logs/trainB_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch)
AN=$(sbatch --parsable $A -p ice-cpu -t 1:00:00 -J W5-analysis -o $R/logs/analysis_%j.out \
     --dependency=afterany:$RS:$TA:$TB pace/research/W5_analysis.sbatch)
echo "smoke $SM rescore $RS trainA $TA trainB $TB analysis $AN"
