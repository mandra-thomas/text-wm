#!/bin/bash
# Submit SIcal: two GPU workers (no dependency between them; each gates itself on its own smoke run) and the CPU report
# after both. From the ICE checkout at the freeze tag:
#   cd $R/code && R=/storage/ice1/2/1/gmat3/research/SIcal bash pace/research/SIcal_submit.sh   (DRYRUN=1 prints only)
# Worst case: worker A 1:48 + worker B 1:10 on one GPU each = 2.97 GPU-hours (SIcal's ledger cap: 3.0). The report job
# uses no GPU.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SIcal}
GPU=(-A coc -q coc-ice -p ice-gpu --gres=gpu:1 "--constraint=gpu-l40s|gpu-h100|gpu-h200" --nice=300)
if [[ -z "${DRYRUN:-}" ]]; then
  [[ "$(pwd -P)" == "$(cd "$R/code" && pwd -P)" ]] || { echo "run this from $R/code"; exit 1; }
  # shellcheck disable=SC1091
  source pace/research/SIcal_guard.sh; sical_guard smoke || exit 1
  PYTHONPATH=$R/code /storage/ice1/2/1/gmat3/envs/train/bin/python scripts/research/SIcal_build_probes.py \
    --check-dir "$R/probes" --expected pace/research/probes_sical.expected.json || exit 1
  for f in "$R"/gates/* "$R"/smoke/* "$R"/runs/* "$R"/analysis/*; do [[ -e "$f" ]] && { echo "already present: $f"; exit 1; }; done
  mkdir -p "$R/logs"
  SB=sbatch
else
  SB="echo sbatch"
fi
A=$(R=$R WORKER=A $SB --export=ALL --parsable "${GPU[@]}" --deadline=2026-12-16T13:48:00 -t 1:48:00 -J SIcal-A \
    -o "$R/logs/A_%j.out" pace/research/SIcal_job.sbatch)
[[ -n "${DRYRUN:-}" ]] && { echo "$A" >&2; A=1; }
B=$(R=$R WORKER=B $SB --export=ALL --parsable "${GPU[@]}" --deadline=2026-12-16T13:10:00 -t 1:10:00 -J SIcal-B \
    -o "$R/logs/B_%j.out" pace/research/SIcal_job.sbatch)
[[ -n "${DRYRUN:-}" ]] && { echo "$B" >&2; B=2; }
C=$(R=$R $SB --export=ALL --parsable -A coc -q coc-ice -p ice-cpu --nice=300 --dependency=afterany:$A:$B -t 0:30:00 \
    -J SIcal-report -o "$R/logs/report_%j.out" pace/research/SIcal_report.sbatch)
[[ -n "${DRYRUN:-}" ]] && echo "$C" >&2
echo "submitted: worker A $A, worker B $B, report $C"
