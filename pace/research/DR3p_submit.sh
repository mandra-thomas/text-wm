#!/bin/bash
# DR3p chain (notes/research/DR3p_design.md, section 10): prepare (CPU) -> GPU (afterok) -> analysis (afterany).
# Three queue slots. Usage, from the frozen ICE checkout: bash pace/research/DR3p_submit.sh minimal|full
# The coordinator submits, after the owner's approval and the ledger reservation; never run by the design agent.
set -euo pipefail
VERSION=${1:?minimal or full}
case "$VERSION" in
  minimal) LIMIT=2:25:00 ;;     # design section 10: 2.42 GPU-h
  full)    LIMIT=3:55:00 ;;     # design section 10: 3.92 GPU-h
  *) echo "unknown version"; exit 2 ;;
esac
R=/storage/ice1/2/1/gmat3/research/DR3p
[[ -e "$R/run_$VERSION" ]] && { echo "$R/run_$VERSION exists: refusing to reuse a run folder"; exit 2; }
cd "$R/code"
DL=2026-12-16T12:00:00
A=(-A coc -q coc-ice --nice=0 --deadline=$DL --kill-on-invalid-dep=yes)
P=$(VERSION=$VERSION sbatch --export=ALL "${A[@]}" -p ice-cpu --parsable -o "$R/logs/prep_%j.out" pace/research/DR3p_prep.sbatch)
G=$(VERSION=$VERSION sbatch --export=ALL "${A[@]}" -p ice-gpu -t "$LIMIT" --dependency=afterok:$P --parsable \
    -o "$R/logs/gpu_%j.out" pace/research/DR3p_gpu.sbatch)
N=$(VERSION=$VERSION sbatch --export=ALL "${A[@]}" -p ice-cpu --dependency=afterany:$G --parsable \
    -o "$R/logs/analysis_%j.out" pace/research/DR3p_analysis.sbatch)
echo "version $VERSION: prep $P, gpu $G (limit $LIMIT), analysis $N"
