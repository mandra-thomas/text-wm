#!/bin/bash
# Submit Workstream B's grid as 6 jobs (one per generator x seed), each running the 12 base-model arms then the 5
# Instruct-backbone arms. Needs the smoke and HP job ids from B_submit_chain.sh:  bash B_submit_grid.sh SMOKE_ID HP_ID
# (Replaces the 12-job grid of B_submit_chain.sh because ICE allows 50 queued jobs per user; same runs, same gate.)
set -euo pipefail
SM=$1; HP=$2
R=/storage/ice1/2/1/gmat3/research/B
PROBES=$R/probes/probes.jsonl; GATE=$R/hp/gate.json
A="-A coc -q coc-ice"
for GEN in LR1 LR9; do
  for SEED in 0 1 2; do
    L=$R/runlists/grid_${GEN}_s${SEED}.txt; : > $L
    for ARM in rand S P P5 PR M25 M50 M75 R T Q C; do echo "allenai/OLMo-2-0425-1B $GEN $ARM $SEED" >> $L; done
    for ARM in rand S P T M50; do echo "allenai/OLMo-2-0425-1B-Instruct $GEN $ARM $SEED" >> $L; done
    J=$(sbatch --parsable $A -p ice-gpu -t 7:00:00 -J B-grid -o $R/logs/grid_%j.out --dependency=afterok:$SM,afterany:$HP \
      --export=ALL,RUNLIST=$L,OUTROOT=$R/runs,PROBES=$PROBES,GATE=$GATE pace/research/B_runs.sbatch)
    echo "grid $GEN seed$SEED: $J"
  done
done
