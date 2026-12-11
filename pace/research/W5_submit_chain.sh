#!/bin/bash
# Submit W5's chain on ICE from the frozen checkout (design section 7). GPU limits: 13+38+38+30 min = 1.98 GPU-h (cap 2).
# Reserve that in the shared ledger BEFORE running this. Everything checkable is checked here, before any GPU time.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/W5
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd $R/code
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git describe --tags --exact-match
PYTHONPATH=. $PY -c "
import scipy, peft, torch
from wf.research.w5.checks import assert_probe_file; assert_probe_file('$R/probes/w5_probes_LR9.jsonl'); print('probe file ok')"
test -s /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
test -s /storage/ice1/2/1/gmat3/research/B/runs/OLMo-2-0425-1B/LR9/M25/seed0/scores_final.jsonl
test -d "$($PY -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")"
for f in check_probes.jsonl check_expected.jsonl B_adapters_ICE_sha256_2026-12-11.txt; do test -s $R/probes/$f; done
while read -r A S; do
  test -s /storage/ice1/2/1/gmat3/research/B/runs/OLMo-2-0425-1B/LR9/$A/seed$S/adapter_final/adapter_model.safetensors \
    || { echo "adapter $A seed$S not restored"; exit 4; }
done < pace/research/W5_runlists/rescore.txt
test ! -e $R/gate/gate.json || { echo "a gate.json already exists"; exit 5; }
mkdir -p $R/logs
JOBS=""; trap '[[ -n "$JOBS" ]] && scancel $JOBS' ERR      # a refused sbatch must not leave part of the chain queued
A="-A coc -q coc-ice --nice=600 --kill-on-invalid-dep=yes"
SM=$(MODE=smoke sbatch --parsable $A -p ice-gpu -t 0:13:00 -J W5-smoke -o $R/logs/smoke_%j.out --export=ALL pace/research/W5_job.sbatch); JOBS="$JOBS $SM"
RS=$(MODE=rescore RUNLIST=pace/research/W5_runlists/rescore.txt sbatch --parsable $A -p ice-gpu -t 0:38:00 -J W5-rescore \
     -o $R/logs/rescore_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch); JOBS="$JOBS $RS"
TA=$(MODE=train RUNLIST=pace/research/W5_runlists/trainA.txt sbatch --parsable $A -p ice-gpu -t 0:38:00 -J W5-trainA \
     -o $R/logs/trainA_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch); JOBS="$JOBS $TA"
TB=$(MODE=train RUNLIST=pace/research/W5_runlists/trainB.txt sbatch --parsable $A -p ice-gpu -t 0:30:00 -J W5-trainB \
     -o $R/logs/trainB_%j.out --dependency=afterok:$SM --export=ALL pace/research/W5_job.sbatch); JOBS="$JOBS $TB"
AN=$(sbatch --parsable -A coc -q coc-ice --nice=600 -p ice-cpu -t 1:00:00 -J W5-analysis -o $R/logs/analysis_%j.out \
     --dependency=afterany:$RS:$TA:$TB pace/research/W5_analysis.sbatch)
echo "smoke $SM rescore $RS trainA $TA trainB $TB analysis $AN"
