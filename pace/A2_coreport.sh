#!/bin/bash
# Workstream A2, deviation D-A2-2: the multi-scale co-report, run AFTER the frozen chain has finished (the analysis job
# 7591933 has written analysis/A2_metrics.json). Not a job of the chain and not a change to it. CPU only, seconds:
# run on the ICE login node from the A2 checkout, or locally on the archived copy with the same arguments.
#   bash pace/A2_coreport.sh
set -euo pipefail
A2=/storage/ice1/2/1/gmat3/research/A2
CODE="$(cd "$(dirname "$0")/.." && pwd -P)"
[[ "${CODE}" == "${A2}/code" ]] || { echo "run from ${A2}/code"; exit 1; }
[[ -f "${A2}/analysis/A2_metrics.json" ]] || { echo "the frozen analysis has not run yet; run this after it"; exit 1; }
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
"${PY}" scripts/research/A2_coreport.py --runs "${A2}/runs" --items "${A2}/items" \
  --plan "base,S:1-3,P:1-3,R:1-3" --out "${A2}/analysis/A2_coreport.json"
echo "$(date -Iseconds) coreport at $(git -C "${CODE}" describe --tags --always)" >> "${A2}/jobs.txt"
