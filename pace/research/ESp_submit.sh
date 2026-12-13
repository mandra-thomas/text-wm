#!/bin/bash
# Submit ESp from the ICE checkout at the freeze tag (the coordinator does this, after the owner's or the coordinator's
# approval and a ledger reservation). VERSION=minimal (DR3's Qwen adapters) or fuller (also W8d's 7B and B2's 1B).
# At most three queue slots: ESp-qwen, [ESp-olmo], ESp-analysis.
#   ledger: reserve ESp 1.0 (minimal) or 1.75 (fuller: + 0.75 for the OLMo job), jobs pending
# MODE=continue (after a GPU job stopped on its time budget; planned, not a retry): resubmits only the platforms named in
# PLATFORMS_CONT (for example "qwen") with LIMIT (for example 0:30:00, the remaining cap) and a fresh analysis job
# after them; finished models are skipped. Cancel the earlier analysis job first if it is still pending. DEP_EXTRA lists
# any other ESp GPU job still running (for example the OLMo job, "7720001"), so the new analysis waits for it too.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESp
VERSION=${VERSION:-minimal}
MODE=${MODE:-new}
cd "$R/code"
COMMON=(-A coc -q coc-ice -p ice-gpu --nice=300 --deadline=2026-12-16T10:00:00)
if [[ "$MODE" == continue ]]; then
  CON=$([[ "${PLATFORMS_CONT:?}" == qwen ]] && echo 'gpu-h100|gpu-h200' || echo 'gpu-h200')
  Q=$(PLATFORMS="$PLATFORMS_CONT" sbatch --parsable --export=ALL "${COMMON[@]}" -t "${LIMIT:?}" --constraint="$CON" \
      -J ESp-cont -o "$R/logs/cont_%j.out" pace/research/ESp_gpu.sbatch)
  A=$(sbatch --parsable -A coc -q coc-ice -p ice-cpu --nice=300 --dependency=afterany:$Q${DEP_EXTRA:+:$DEP_EXTRA} \
      -o "$R/logs/analysis_%j.out" pace/research/ESp_analysis.sbatch)
  echo "ESp-cont $Q ESp-analysis $A"; echo "continue $Q $A" >> "$R/JOBS"; exit 0
fi
Q=$(PLATFORMS="qwen" sbatch --parsable --export=ALL "${COMMON[@]}" -t 1:00:00 --constraint='gpu-h100|gpu-h200' \
    -J ESp-qwen -o "$R/logs/qwen_%j.out" pace/research/ESp_gpu.sbatch)
DEP="$Q"
echo "ESp-qwen $Q"
if [[ "$VERSION" == fuller ]]; then
  O=$(PLATFORMS="olmo7 olmo1" sbatch --parsable --export=ALL "${COMMON[@]}" -t 0:45:00 --constraint='gpu-h200' \
      -J ESp-olmo -o "$R/logs/olmo_%j.out" pace/research/ESp_gpu.sbatch)
  DEP="$DEP:$O"
  echo "ESp-olmo $O"
fi
A=$(sbatch --parsable -A coc -q coc-ice -p ice-cpu --nice=300 --dependency=afterany:$DEP \
    -o "$R/logs/analysis_%j.out" pace/research/ESp_analysis.sbatch)
echo "ESp-analysis $A"
echo "$Q ${O:-} $A" >> "$R/JOBS"
