#!/bin/bash
# Submit Workstream B's chain on ICE (run from the ICE checkout /storage/ice1/2/1/gmat3/research/B/code).
#   probes (2 CPU jobs, one per generator) -> concat (CPU) -> smoke (GPU) and LR runs + gate (GPU)
#   -> primary grid (6 GPU jobs) and Instruct expansion (6 GPU jobs), each needing smoke afterok and gate pass.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
mkdir -p $R/logs $R/probes $R/runlists
A="-A coc -q coc-ice"
P1=$(sbatch --parsable $A -p ice-cpu -c 2 --mem=8G -t 3:00:00 -J B-probes-LR1 -o $R/logs/probes_LR1_%j.out \
  --wrap "cd $R/code && PYTHONPATH=$R/code $PY scripts/research/B_build_probes.py $R/probes --gen LR1")
P2=$(sbatch --parsable $A -p ice-cpu -c 2 --mem=8G -t 3:00:00 -J B-probes-LR9 -o $R/logs/probes_LR9_%j.out \
  --wrap "cd $R/code && PYTHONPATH=$R/code $PY scripts/research/B_build_probes.py $R/probes --gen LR9")
PC=$(sbatch --parsable $A -p ice-cpu -c 1 --mem=4G -t 0:15:00 -J B-probes-cat -o $R/logs/probes_cat_%j.out \
  --dependency=afterok:$P1:$P2 \
  --wrap "cat $R/probes/probes_LR1.jsonl $R/probes/probes_LR9.jsonl > $R/probes/probes.jsonl && sha256sum $R/probes/probes.jsonl > $R/probes/probes.sha256")
PROBES=$R/probes/probes.jsonl
SM=$(sbatch --parsable $A -p ice-gpu -t 1:00:00 -o $R/logs/smoke_%j.out --dependency=afterok:$PC \
  --export=ALL,SMOKE=1,OUTROOT=$R/hp,PROBES=$PROBES pace/research/B_hp.sbatch)
HP=$(sbatch --parsable $A -p ice-gpu -t 3:00:00 -o $R/logs/hp_%j.out --dependency=afterok:$PC \
  --export=ALL,OUTROOT=$R/hp,PROBES=$PROBES pace/research/B_hp.sbatch)
echo "probes $P1 $P2 cat $PC smoke $SM hp $HP"
GATE=$R/hp/gate.json
ARMS1="rand S P P5 PR M25 M50 M75 R T Q C"
ARMS2="rand S P T M50"
for GEN in LR1 LR9; do
  for SEED in 0 1 2; do
    L=$R/runlists/base_${GEN}_s${SEED}.txt; : > $L
    for ARM in $ARMS1; do echo "allenai/OLMo-2-0425-1B $GEN $ARM $SEED" >> $L; done
    J=$(sbatch --parsable $A -p ice-gpu -t 4:00:00 -J B-grid -o $R/logs/grid_%j.out --dependency=afterok:$SM,afterany:$HP \
      --export=ALL,RUNLIST=$L,OUTROOT=$R/runs,PROBES=$PROBES,GATE=$GATE pace/research/B_runs.sbatch)
    echo "grid base $GEN seed$SEED: $J"
    L=$R/runlists/instruct_${GEN}_s${SEED}.txt; : > $L
    for ARM in $ARMS2; do echo "allenai/OLMo-2-0425-1B-Instruct $GEN $ARM $SEED" >> $L; done
    J=$(sbatch --parsable $A -p ice-gpu -t 2:30:00 -J B-instr -o $R/logs/instr_%j.out --dependency=afterok:$SM,afterany:$HP \
      --export=ALL,RUNLIST=$L,OUTROOT=$R/runs,PROBES=$PROBES,GATE=$GATE pace/research/B_runs.sbatch)
    echo "grid instruct $GEN seed$SEED: $J"
  done
done
