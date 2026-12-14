#!/bin/bash
# Submit DR's chain once, from /storage/ice1/2/1/gmat3/research/DR/code at the freeze tag (notes/research/DR_design.md,
# section 9). Three jobs, three queue slots:
#   DR-gpu       GPU pipeline: smoke -> smoke gate -> seeds 0-1 -> competence gate -> seeds 2-7   (-t 5:40, 1 GPU)
#   DR-w6        CPU: the same family on W6's from-scratch platform, 30 seeds, with its own gate and analysis
#   DR-analysis  CPU: the OLMo analysis and report, after both (afterany); refuses while training may continue
# Worst case 5.67 GPU-hours (the GPU job's limit). Reserve it in the ledger first.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
mkdir -p $R/logs $R/runs $R/refs
cd $R/code
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
git tag --points-at HEAD | grep -q '^research-DR-design-frozen-' || { echo "not at a DR freeze tag"; exit 3; }
[[ -f $R/JOBS ]] && { echo "already submitted: $(cat $R/JOBS)"; exit 3; }
[[ "$(sha256sum $R/probes/probes.jsonl | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe file differs from B2's hash"; exit 3; }
gunzip -c notes/research/DR_refs.json.gz > $R/refs/DR_refs.json
[[ "$(sha256sum $R/refs/DR_refs.json | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR_refs.sha256)" ]] || { echo "reference file differs from its hash"; exit 3; }
(cd /storage/ice1/2/1/gmat3/research/W6/out/runs/pre/sym/ref/n80000/LR1/hist && sha256sum -c --quiet $R/code/notes/research/DR_w6_pre.sha256) \
  || { echo "W6 starting models missing or changed"; exit 3; }
A="-A coc -q coc-ice --nice=300 --kill-on-invalid-dep=yes"
note() { echo "$1 $2" | tee -a $R/JOBS; }
git rev-parse HEAD > $R/COMMIT          # the accepted commit for every run (a logged re-tag appends its own)
: > $R/JOBS
G=$(sbatch --parsable $A -p ice-gpu -t 5:40:00 --deadline=2026-12-16T17:40:00 -J DR-gpu -o $R/logs/gpu_%j.out pace/research/DR_gpu.sbatch)
note gpu $G
W=$(sbatch --parsable $A -p ice-cpu -t 8:00:00 --deadline=2026-12-16T20:00:00 -J DR-w6 -o $R/logs/w6_%j.out pace/research/DR_w6.sbatch)
note w6 $W
AN=$(sbatch --parsable $A -J DR-analysis -o $R/logs/analysis_%j.out --dependency=afterany:$G:$W pace/research/DR_analysis.sbatch)
note analysis $AN
