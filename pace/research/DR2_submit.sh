#!/bin/bash
# Submit DR2 once, from /storage/ice1/2/1/gmat3/research/DR2/code at the freeze tag (DR2_design.md, section 9).
#   DR2-calib (GPU, 3:20) -> DR2-main (GPU, 8:30; afterok, and checks the calibration gate) -> DR2-analysis (CPU, afterany)
# Worst case 11.83 GPU-hours (cap 12). Reserve it in the ledger first.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR2
mkdir -p $R/logs $R/runs
cd $R/code
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep -q '^research-DR2-design-frozen-' || { echo "not at a DR2 freeze tag"; exit 3; }
[[ -f $R/JOBS ]] && { echo "already submitted: $(cat $R/JOBS)"; exit 3; }
(cd $R/probes && sha256sum -c --quiet $R/code/notes/research/DR2_probes.sha256 && sha256sum -c --quiet $R/code/notes/research/DR2_refs.sha256 \
   && sha256sum -c --quiet $R/code/notes/research/DR2_probes_calib.sha256) || { echo "probe or reference file differs from its hash"; exit 3; }
git rev-parse HEAD > $R/COMMIT
A="-A coc -q coc-ice --nice=300 --kill-on-invalid-dep=yes"
note() { echo "$1 $2" | tee -a $R/JOBS; }
: > $R/JOBS
C=$(sbatch --parsable $A -p ice-gpu -t 3:20:00 --deadline=2026-12-16T05:00:00 -J DR2-calib -o $R/logs/calib_%j.out pace/research/DR2_calib.sbatch)
note calib $C
M=$(sbatch --parsable $A -p ice-gpu -t 8:30:00 --deadline=2026-12-16T19:30:00 -J DR2-main -o $R/logs/main_%j.out --dependency=afterok:$C pace/research/DR2_main.sbatch)
note main $M
AN=$(sbatch --parsable $A -J DR2-analysis -o $R/logs/analysis_%j.out --dependency=afterany:$M pace/research/DR2_analysis.sbatch)
note analysis $AN
