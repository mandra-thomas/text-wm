#!/usr/bin/env bash
# Submit one outcome-format stage. Run on ICE. The checkout must already be the FMT tag.
set -euo pipefail
TAG=research-DSPA-deviation-2026-12-17-FMT2
CODE=/storage/ice1/2/1/gmat3/research/DSPA/exec/${TAG}
BASE=/storage/ice1/2/1/gmat3/research/DSPA
ITEMS=data/ds_pa/depdag_v1.jsonl.gz
COMMON=(-A coc -q coc-ice -p ice-gpu,coc-gpu --gres=gpu:1 --mem=64G --constraint='(gpu-l40s|gpu-a40|A100-80GB|gpu-h100|gpu-h200)')
export DSPA_CODE_HINT="${CODE}" DSPA_MODEL=qwen3.5-9b DSPA_MARGIN=30 DSPA_MIN_MIB=40000
cmd="${1:?qual or shard}"
case "${cmd}" in
  qual)
    export DSPA_GATE=1
    export DSPA_TASKS="outcome_qual|${ITEMS}|qual|blind|0/1|0"
    export DSPA_DONE="${BASE}/runs/outcome_qual/qwen3.5-9b/COMPLETE"
    sbatch --parsable --export=ALL --job-name=FMT-qual -t 00:10:00 "${COMMON[@]}" "${CODE}/pace/research/DSPA_outcome.sbatch"
    ;;
  shard)
    i="${2:?shard index}"
    export DSPA_GATE=0
    export DSPA_TASKS="outcome_dev|${ITEMS}|qual|aware+swapped+neutral|${i}/4|0;outcome_conf|${ITEMS}|confirmatory||${i}/4|0"
    export DSPA_DONE="${BASE}/runs/outcome_fmt/COMPLETE_s${i}"
    sbatch --parsable --export=ALL --job-name="FMT-s${i}" -t 00:11:00 "${COMMON[@]}" "${CODE}/pace/research/DSPA_outcome.sbatch"
    ;;
  *)
    echo "usage: FMT_submit.sh qual|shard N" >&2
    exit 2
    ;;
esac
