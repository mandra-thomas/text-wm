#!/bin/bash
# Submit B2's whole chain once (from /storage/ice1/2/1/gmat3/research/B2/code at the freeze tag). Six jobs:
#   smoke (GPU, 0:30) -> stage 1 in two jobs (GPU, 3:15 each) -> screening gate (CPU) -> stage 2 (GPU, 6:30)
#   -> analysis and report (CPU). Worst case 13.5 GPU-h against the cap of 14. Reserve it in the ledger first.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/B2
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
mkdir -p $R/logs $R/smoke $R/runs
cd $R/code
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
[[ -f $R/JOBS ]] && { echo "already submitted: $(cat $R/JOBS)"; exit 3; }
[[ "$(sha256sum $R/probes/probes.jsonl | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs from the committed hash"; exit 3; }
A="-A coc -q coc-ice --nice=0 --kill-on-invalid-dep=yes"
C="cd $R/code && PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1 $PY scripts/research/B2_analysis.py"
SM=$(STAGE=smoke sbatch --parsable --export=ALL $A -p ice-gpu -t 0:30:00 -J B2-smoke -o $R/logs/smoke_%j.out pace/research/B2_runs.sbatch)
S1A=$(STAGE=1 SEEDS="3 4 5" sbatch --parsable --export=ALL $A -p ice-gpu -t 3:15:00 -J B2-s1a -o $R/logs/s1a_%j.out --dependency=afterok:$SM pace/research/B2_runs.sbatch)
S1B=$(STAGE=1 SEEDS="6 7 8" sbatch --parsable --export=ALL $A -p ice-gpu -t 3:15:00 -J B2-s1b -o $R/logs/s1b_%j.out --dependency=afterok:$SM pace/research/B2_runs.sbatch)
G=$(sbatch --parsable $A -p ice-cpu -c 2 --mem=16G -t 0:30:00 -J B2-gate -o $R/logs/gate_%j.out --dependency=afterany:$S1A:$S1B \
  --wrap "$C gate $R/runs $R/probes/probes.jsonl $R/gate_expand.json")
S2=$(STAGE=2 sbatch --parsable --export=ALL $A -p ice-gpu -t 6:30:00 -J B2-s2 -o $R/logs/s2_%j.out --dependency=afterok:$G pace/research/B2_runs.sbatch)
AN=$(sbatch --parsable $A -p ice-cpu -c 2 --mem=16G -t 1:00:00 -J B2-analysis -o $R/logs/analysis_%j.out --dependency=afterany:$S2 \
  --wrap "$C analyse $R/runs $R/probes/probes.jsonl $R/analysis --gate-file $R/gate_expand.json")
echo "smoke $SM stage1 $S1A $S1B gate $G stage2 $S2 analysis $AN" | tee $R/JOBS
