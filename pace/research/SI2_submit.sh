#!/bin/bash
# Submit the SI2 chain (notes/research/SI2_design.md, section 11) from the ICE checkout at the freeze tag.
#   R=/storage/ice1/2/1/gmat3/research/SI2 bash pace/research/SI2_submit.sh     (DRYRUN=1 prints the commands)
# smoke -> stage1 (afterok) -> stage2: seeds 0+1 and seed 2 (afterok) -> stage3: seeds 3-7 (afterany stage2; runs its
# own release gate first) -> analysis (afterany, CPU). Six jobs. A failed smoke or stage-1 gate makes its job exit 1,
# so the jobs that depend on it with afterok are cancelled (--kill-on-invalid-dep=yes). Worst-case GPU-hours (sum of
# the time limits): 0.42 + 0.75 + 3.33 + 1.75 + 3.08 = 9.33 of the 10 cap.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2}
mkdir -p "$R/logs"
G=(-A coc -q coc-ice -p ice-gpu --gres=gpu:1 "--constraint=gpu-l40s|gpu-a100|gpu-h100|gpu-h200" --nice=300
   --deadline=2026-12-16T20:00:00)
C=(-A coc -q coc-ice -p ice-cpu --nice=300 --deadline=2026-12-16T21:00:00)
run() { if [[ -n "${DRYRUN:-}" ]]; then echo "DRYRUN: STAGE=$STAGE SEEDS=${SEEDS:-} EST_MIN=${EST_MIN:-} $*" >&2; echo "DRY$RANDOM"; else "$@"; fi; }
J=pace/research/SI2_job.sbatch
D=--kill-on-invalid-dep=yes
SM=$(STAGE=smoke EST_MIN=5 R=$R run sbatch --export=ALL --parsable "${G[@]}" -t 0:25:00 -J SI2-smoke -o "$R/logs/smoke_%j.out" $J)
S1=$(STAGE=stage1 R=$R run sbatch --export=ALL --parsable "${G[@]}" -t 0:45:00 -J SI2-stage1 -o "$R/logs/stage1_%j.out" \
  --dependency=afterok:$SM $D $J)
S2A=$(STAGE=stage2 SEEDS=0+1 PARALLEL_JOBS=2 R=$R run sbatch --export=ALL --parsable "${G[@]}" -t 3:20:00 \
    -J SI2-s2a -o "$R/logs/stage2a_%j.out" --dependency=afterok:$S1 $D $J)
S2B=$(STAGE=stage2 SEEDS=2 PARALLEL_JOBS=2 R=$R run sbatch --export=ALL --parsable "${G[@]}" -t 1:45:00 \
    -J SI2-s2b -o "$R/logs/stage2b_%j.out" --dependency=afterok:$S1 $D $J)
S3=$(STAGE=stage3 SEEDS=3+4+5+6+7 R=$R run sbatch --export=ALL --parsable "${G[@]}" -t 3:05:00 \
    -J SI2-s3 -o "$R/logs/stage3_%j.out" --dependency=afterany:$S2A:$S2B $J)
AN=$(STAGE=analysis R=$R run sbatch --export=ALL --parsable "${C[@]}" -t 0:30:00 -J SI2-analysis -o "$R/logs/analysis_%j.out" \
  --dependency=afterany:$S3 $J)
echo "smoke=$SM stage1=$S1 stage2=$S2A,$S2B stage3=$S3 analysis=$AN" | tee "$R/logs/submitted_$(date +%Y%m%dT%H%M%S).txt"
