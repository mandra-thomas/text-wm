#!/bin/bash
# OB submission helper (the coordinator runs it; Claude never submits). Run it from the immutable per-tag checkout:
#   git clone <repository> /storage/ice1/2/1/gmat3/research/OB/exec/<tag> && git -C .../exec/<tag> checkout <tag>
#   bash /storage/ice1/2/1/gmat3/research/OB/exec/<tag>/pace/research/OB_submit.sh
# The code directory is derived from this file's own location and must be $EXEC_ROOT/<tag> at an OB tag, clean.
#   MODE=smoke  (default) the CPU stage, then the contrast-blind smoke (at most 0.5 GPU-h). Two jobs.
#   MODE=main   the main GPU job and its analysis (after the smoke gate passed and the main run was approved).
#   VERSION=minimal (arms S,P,A,R; 8 seeds; limit 6:00) or expanded (S,P,A,R,M25; 12 seeds; limit 11:00).
# The CPU stage builds episodes for the seeds of the VERSION given at MODE=smoke (expanded by default, so that either
# version can follow). Variables reach the jobs as command prefixes (VAR=... sbatch --export=ALL), never in --export's
# list (commas there cut values).
set -euo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$CODE/pace/research/OB_config.sh"
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep -E "$TAG_PATTERN" | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an OB tag"; exit 3; }
[[ "$CODE" == "$EXEC_ROOT/$TAG" ]] || { echo "run me from $EXEC_ROOT/$TAG (this is $CODE)"; exit 3; }
MODE=${MODE:-smoke}; VERSION=${VERSION:-expanded}
case "$VERSION" in
  minimal)  ARMS=S,P,A,R;     NSEED=8;  LIMIT=${LIMIT:-6:00:00} ;;
  expanded) ARMS=S,P,A,R,M25; NSEED=12; LIMIT=${LIMIT:-11:00:00} ;;
  *) echo "VERSION must be minimal or expanded"; exit 2 ;;
esac
SEEDS=$(seq 1701 $((1700 + NSEED)) | tr '\n' ' ')
mkdir -p "$R/logs"
COMMON=("${ACCOUNT[@]}" --nice="$NICE" --deadline="$DEADLINE")
if [[ "$MODE" == smoke ]]; then
  C=$(OB_CODE="$CODE" OB_SEEDS="$SEEDS" OB_ARMS="$ARMS" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-cpu \
      -t 2:00:00 -o "$R/logs/cpu_%j.out" "$CODE/pace/research/OB_cpu.sbatch")
  S=$(OB_CODE="$CODE" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-gpu --constraint="$GPU_CONSTRAINT" \
      -t 0:30:00 --dependency=afterok:$C -o "$R/logs/smoke_%j.out" "$CODE/pace/research/OB_smoke.sbatch")
  echo "$TAG cpu $C smoke $S" | tee -a "$R/JOBS"
elif [[ "$MODE" == main ]]; then
  python3 -c "import json,sys; g=json.load(open('$R/gates/smoke_gate.json')); sys.exit(0 if g['pass'] else 1)" \
    || { echo "the smoke gate has not passed: main not submitted"; exit 3; }
  M=$(OB_CODE="$CODE" OB_SEEDS="$SEEDS" OB_ARMS="$ARMS" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-gpu \
      --constraint="$GPU_CONSTRAINT" -t "$LIMIT" --time-min=2:00:00 -o "$R/logs/main_%j.out" "$CODE/pace/research/OB_main.sbatch")
  A=$(OB_CODE="$CODE" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-cpu -t 0:30:00 --dependency=afterany:$M \
      -o "$R/logs/analysis_%j.out" "$CODE/pace/research/OB_analysis.sbatch")
  echo "$TAG $VERSION main $M analysis $A" | tee -a "$R/JOBS"
else
  echo "MODE must be smoke or main"; exit 2
fi
