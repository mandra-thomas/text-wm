#!/bin/bash
# FM chain, first step (notes/research/FM_design.md section 10). Run on ICE's login node from the checkout at the freeze
# tag, AFTER reserving the worst case in the shared ledger (the sum of the GPU limits in design.JOBS).
# At most three FM jobs exist at a time; each CPU job submits the next stage itself (fm_lib.sh):
#   this script submits  smoke (GPU) and gate (CPU, after the smoke whether it succeeded or not);
#   gate, if it passes, submits  main (GPU, stage 1) and analyse1 (CPU, after main);
#   analyse1, if the expansion rule passes, submits  expand (GPU, stage 2) and analyse2 (CPU, after expand).
# Safe to run again: a job with a marker in chain/ is not submitted twice.
set -euo pipefail
FM_ROOT="${FM_ROOT:-/storage/ice1/2/1/gmat3/research/FM}"
cd "${FM_ROOT}/code"
git describe --tags --match 'research-FM-design-frozen-*' --exact-match HEAD
FM_RETRY_MAX="${FM_RETRY_MAX:-1}"  # interactive: one attempt, then say so
# shellcheck disable=SC1091
source pace/fm_lib.sh
SM=$(fm_submit_job smoke pace/fm_gpu.sbatch smoke "$(fm_job smoke models)" "$(fm_job smoke time)" ice-gpu "") || exit 1
GA=$(fm_submit_job gate pace/fm_cpu.sbatch gate none 7:30:00 ice-cpu "afterany:${SM}") || exit 1
echo "smoke ${SM}, gate ${GA}"
