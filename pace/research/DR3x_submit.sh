#!/bin/bash
# DR3x chain (notes/research/DR3x_design.md, appendix A; WITHDRAWN after review: do not run). NOT RUN: proposal only. Run once by the coordinator, from the
# ICE checkout at the freeze tag, AFTER the owner's approval of an allocation and the ledger reservation:
#   VERSION=minimal (ARMS "rm1 rmh", limit 2:10:00)  or  VERSION=fuller (ARMS "rm1 rmh r0", limit 3:05:00)
# Writes COMMIT and JOBS. At most 3 queue slots: exposure (CPU), GPU, analysis (CPU).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3x
cd "$R/code"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3x-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "not at a DR3x freeze tag"; exit 3; }
[[ "$(sha256sum "$R/probes/probes_DR3x.jsonl" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3x_probes.sha256)" ]] \
  || { echo "probe hash (build it with scripts/research/DR3x_build_probes.py on ice-cpu and compare)"; exit 3; }
case "${VERSION:?set VERSION=minimal or fuller}" in
  minimal) ARMS="rm1 rmh"; LIMIT=2:10:00 ;;
  fuller)  ARMS="rm1 rmh r0"; LIMIT=3:05:00 ;;
  *) echo "VERSION must be minimal or fuller"; exit 3 ;;
esac
git rev-parse HEAD > "$R/COMMIT"; mkdir -p "$R/logs"
E=$(sbatch --parsable -A coc -q coc-ice --nice=1000 --deadline=2026-12-16T17:00:00 -o "$R/logs/exposure_%j.out" \
    pace/research/DR3x_exposure.sbatch)
G=$(ARMS="$ARMS" sbatch --parsable --export=ALL -A coc -q coc-ice --nice=1000 -t "$LIMIT" --deadline=2026-12-16T12:00:00 \
    -o "$R/logs/gpu_%j.out" pace/research/DR3x_gpu.sbatch)
F=$(sbatch --parsable -A coc -q coc-ice --nice=1000 --deadline=2026-12-16T17:00:00 --dependency=afterany:$G:$E \
    -o "$R/logs/analysis_%j.out" pace/research/DR3x_analysis.sbatch)
printf "version %s arms %s limit %s\nexposure %s\ngpu %s\nanalysis %s\n" "$VERSION" "$ARMS" "$LIMIT" "$E" "$G" "$F" | tee -a "$R/JOBS"
