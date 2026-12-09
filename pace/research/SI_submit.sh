#!/bin/bash
# Submit the selective-invariance pilot (v2 section 11): smoke -> stage 1 -> stage 2 (three jobs, one per seed), each
# depending on the previous and each checking its gate file itself. Variables are passed as VAR=... sbatch
# --export=ALL (never --export=ALL,VAR=a,b, which splits values at commas). DRYRUN=1 prints the commands instead.
#   bash pace/research/SI_submit.sh          (from the frozen checkout in $R/code)
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI}
A=(-A coc -q coc-ice -p ice-gpu,coc-gpu --nice=2500 --deadline=2026-12-15T12:00:00)
run() {
  if [[ "${DRYRUN:-0}" == "1" ]]; then echo "$*" >&2; echo "DRY$RANDOM"; else "$@"; fi
}
mkdir -p "$R/logs" "$R/runlists" 2>/dev/null || true
SM=$(STAGE=smoke R=$R run sbatch --export=ALL --parsable "${A[@]}" -t 0:45:00 -J SI-smoke -o "$R/logs/smoke_%j.out" pace/research/SI_job.sbatch)
echo "smoke: $SM"
S1=$(STAGE=stage1 R=$R run sbatch --export=ALL --parsable "${A[@]}" -t 3:00:00 -J SI-stage1 -o "$R/logs/stage1_%j.out" \
     --dependency=afterok:$SM pace/research/SI_job.sbatch)
echo "stage1: $S1"
for SEED in 0 1 2; do
  L=$R/runlists/stage2_seed${SEED}.txt
  # core first; the pre-set drop order last (NSEL@1, then SELX, then DUPX are dropped first if the cap binds)
  if [[ "${DRYRUN:-0}" != "1" ]]; then
    printf '%s\n' "SEL $SEED" "DUP $SEED" "NSEL@0.0625 $SEED" "NSEL@0.25 $SEED" "NSEL@1 $SEED" "SELX $SEED" "DUPX $SEED" > "$L"
  fi
  J=$(STAGE=stage2 R=$R RUNLIST=$L run sbatch --export=ALL --parsable "${A[@]}" -t 5:00:00 -J SI-stage2 \
      -o "$R/logs/stage2_s${SEED}_%j.out" --dependency=afterok:$S1 pace/research/SI_job.sbatch)
  echo "stage2 seed $SEED: $J"
done
