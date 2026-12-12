#!/bin/bash
# Submit FAM's whole chain once, from /storage/ice1/2/1/gmat3/research/FAM/code at the freeze tag. Three jobs (at most
# three of the account's queue slots):
#   calibration stage (GPU, 0:40: fetch, B2's smoke and gate, three calibration runs, untrained backbones scored,
#   calibration gate) -> main stage (GPU, 6:15, afterok) -> analysis and report (CPU, afterany).
# Worst case 6.92 GPU-h (6.95 with the engineering probe). Reserve it in the ledger first. Every GPU job has a deadline that removes it if it has not
# started by 16 Dec 12:00.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/FAM
mkdir -p $R/logs $R/smoke $R/cal $R/runs
cd $R/code
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git describe --tags --exact-match --match 'research-FAM-design-frozen-*' HEAD || { echo "not at a FAM freeze tag"; exit 3; }
[[ -f $R/JOBS ]] && { echo "already submitted: $(cat $R/JOBS)"; exit 3; }
[[ "$(sha256sum $R/probes/probes.jsonl | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs from B2's hash"; exit 3; }
A="-A coc -q coc-ice --nice=300 --kill-on-invalid-dep=yes"
note() { echo "$1 $2" | tee -a $R/JOBS; }          # written job by job, so an interrupted submission cannot be repeated
: > $R/JOBS
J1=$(STAGE=calib sbatch --parsable --export=ALL $A -p ice-gpu -t 0:40:00 --deadline=2026-12-16T12:40:00 -J FAM-calib \
  -o $R/logs/calib_%j.out pace/research/FAM_runs.sbatch)
note calib $J1
J2=$(STAGE=main sbatch --parsable --export=ALL $A -p ice-gpu -t 6:15:00 --deadline=2026-12-16T18:15:00 -J FAM-main \
  -o $R/logs/main_%j.out --dependency=afterok:$J1 pace/research/FAM_runs.sbatch)
note main $J2
J3=$(sbatch --parsable $A -J FAM-analysis -o $R/logs/analysis_%j.out --dependency=afterany:$J2 pace/research/FAM_analysis.sbatch)
note analysis $J3
