#!/bin/bash
# Submit SI2c: one GPU job. From the ICE checkout at the freeze tag:
#   cd $R/code && R=/storage/ice1/2/1/gmat3/research/SI2c bash pace/research/SI2c_submit.sh   (DRYRUN=1 prints only)
# Worst case 2:25 on one GPU = 2.42 GPU-hours (SI2c's share of the SI2 ledger cap: 2.5).
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2c}
if [[ -z "${DRYRUN:-}" ]]; then
  [[ "$(pwd -P)" == "$(cd "$R/code" && pwd -P)" ]] || { echo "run this from $R/code"; exit 1; }
  # shellcheck disable=SC1091
  source pace/research/SI2c_guard.sh; si2c_guard smoke || exit 1
  PYTHONPATH=$R/code /storage/ice1/2/1/gmat3/envs/train/bin/python scripts/research/SI2_build_probes.py \
    --check "$R/probes/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json || exit 1
  for f in "$R"/gates/* "$R"/smoke/* "$R"/runs/*; do [[ -e "$f" ]] && { echo "already present: $f"; exit 1; }; done
  mkdir -p "$R/logs"
fi
CMD=(sbatch --export=ALL --parsable -A coc -q coc-ice -p ice-gpu --gres=gpu:1
     "--constraint=gpu-l40s|gpu-a100|gpu-h100|gpu-h200" --nice=300 --deadline=2026-12-16T14:25:00 -t 2:25:00
     -J SI2c-all -o "$R/logs/all_%j.out" pace/research/SI2c_job.sbatch)
if [[ -n "${DRYRUN:-}" ]]; then echo "DRYRUN: R=$R ${CMD[*]}" >&2; else R=$R "${CMD[@]}"; fi
