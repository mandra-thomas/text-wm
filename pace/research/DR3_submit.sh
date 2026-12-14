#!/bin/bash
# DR3 chain (notes/research/DR3_design.md, section 10). Run once, from the ICE checkout at the freeze tag, AFTER the owner's
# approval has been relayed and the ledger reservation made:
#   python3 .../ledger.py reserve DR3 <calib limit h> ...   (calibration, within the 3.0 cap)
#   and, for the main job, the reservation opened by the coordinator (9.0).
# Writes COMMIT and JOBS.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
cd "$R/code"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "not at a DR3 freeze tag"; exit 3; }
for f in probes probes_calib probes_timing; do
  [[ "$(sha256sum "$R/probes/$f.jsonl" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_$f.sha256)" ]] || { echo "hash $f"; exit 3; }
done
[[ "$(sha256sum "$R/probes/DR3_refs.json" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_refs.sha256)" ]] || { echo "hash refs"; exit 3; }
git rev-parse HEAD > "$R/COMMIT"; mkdir -p "$R/logs"
CAL_LIMIT=${CAL_LIMIT:-2:40:00}
MAIN_LIMIT=${MAIN_LIMIT:-8:50:00}
C=$(sbatch --parsable -A coc -q coc-ice --nice=300 -t "$CAL_LIMIT" --deadline=2026-12-15T20:00:00 \
    -o "$R/logs/calib_%j.out" pace/research/DR3_calib.sbatch)
M=$(sbatch --parsable -A coc -q coc-ice --nice=300 -t "$MAIN_LIMIT" --deadline=2026-12-16T10:00:00 \
    --dependency=afterok:$C -o "$R/logs/main_%j.out" pace/research/DR3_main.sbatch)
F=$(sbatch --parsable -A coc -q coc-ice --nice=300 --dependency=afterany:$M -o "$R/logs/analysis_%j.out" \
    pace/research/DR3_analysis.sbatch)
printf "calib %s\nmain %s\nanalysis %s\n" "$C" "$M" "$F" | tee -a "$R/JOBS"
echo "$F" > "$R/JOB_FINAL"
