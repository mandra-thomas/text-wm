#!/bin/bash
# OB submission helper (the coordinator runs it; Claude never submits or tags). Run it from the immutable per-tag
# checkout:
#   git clone <repository> /storage/ice1/2/1/gmat3/research/OB/exec/<tag> && git -C .../exec/<tag> checkout <tag>
#   bash /storage/ice1/2/1/gmat3/research/OB/exec/<tag>/pace/research/OB_submit.sh
# The code directory is derived from this file's own location and must be $EXEC_ROOT/<tag> at an OB tag, clean.
#   MODE=smoke  (default) the CPU stage (episodes for the smoke seeds and the 8 main seeds), then the contrast-blind
#               smoke (at most 0.5 GPU-h). Two jobs.
#   MODE=main   after the smoke gate passed and the main run was approved. VERSION=minimal: one GPU job "core" (arms
#               S,P,A,R; base model; platform gate). VERSION=expanded: also a parallel GPU job "mix" (arm M25,
#               exploratory, same seeds). Then the analysis job.
# Job limits come from the smoke's measured run time (gates/smoke_gate.json, est_run_sec_main): the limit fits all 8
# seeds, --time-min fits the minimum of 6, both capped at 16 h; a job whose time cannot fit 6 seeds trains nothing.
# Variables reach the jobs as command prefixes (VAR=... sbatch --export=ALL), never in --export's list (commas there
# cut values).
set -euo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$CODE/pace/research/OB_config.sh"
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep -E "$TAG_PATTERN" | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an OB tag"; exit 3; }
[[ "$CODE" == "$EXEC_ROOT/$TAG" ]] || { echo "run me from $EXEC_ROOT/$TAG (this is $CODE)"; exit 3; }
MODE=${MODE:-smoke}; VERSION=${VERSION:-minimal}
SEEDS="1701 1702 1703 1704 1705 1706 1707 1708"; NSEED=8; NMIN=6
mkdir -p "$R/logs" "$R/runs"
COMMON=("${ACCOUNT[@]}" --nice="$NICE" --deadline="$DEADLINE")
if [[ "$MODE" == smoke ]]; then
  C=$(OB_CODE="$CODE" OB_SEEDS="$SEEDS" OB_ARMS=S,P,A,R,M25 sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-cpu \
      -t 2:00:00 -o "$R/logs/cpu_%j.out" "$CODE/pace/research/OB_cpu.sbatch")
  S=$(OB_CODE="$CODE" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-gpu --constraint="$GPU_CONSTRAINT" \
      -t 0:30:00 --dependency=afterok:$C -o "$R/logs/smoke_%j.out" "$CODE/pace/research/OB_smoke.sbatch")
  echo "$TAG cpu $C smoke $S" | tee -a "$R/JOBS"
elif [[ "$MODE" == main ]]; then
  limits() {   # arms -> "LIMIT TIMEMIN" in minutes, from the smoke's measured main-run estimate
    python3 - "$R/gates/smoke_gate.json" "$1" "$NSEED" "$NMIN" <<'PY'
import json, math, sys
g = json.load(open(sys.argv[1])); arms, n, nmin = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
if not g["pass"]:
    sys.exit("the smoke gate has not passed")
est = g["est_run_sec_main"] / 60
full = math.ceil(n * arms * est * 1.15 + 2 * n + 25)
least = math.ceil(nmin * arms * est * 1.15 + 2 * nmin + 15)
print(min(full, 960), min(least, 960))
PY
  }
  read -r LC MC < <(limits 4)
  echo "$([[ $VERSION == expanded ]] && printf 'core\nmix' || printf 'core')" > "$R/runs/MAIN_JOBS"
  M=$(OB_CODE="$CODE" OB_SEEDS="$SEEDS" OB_ARMS=S,P,A,R OB_LABEL=core sbatch --parsable --export=ALL "${COMMON[@]}" \
      -p ice-gpu --constraint="$GPU_CONSTRAINT" -t "$LC" --time-min="$MC" -o "$R/logs/main_core_%j.out" \
      "$CODE/pace/research/OB_main.sbatch")
  DEP=$M
  if [[ "$VERSION" == expanded ]]; then
    read -r LX MX < <(limits 1)
    X=$(OB_CODE="$CODE" OB_SEEDS="$SEEDS" OB_ARMS=M25 OB_LABEL=mix sbatch --parsable --export=ALL "${COMMON[@]}" \
        -p ice-gpu --constraint="$GPU_CONSTRAINT" -t "$LX" --time-min="$MX" -o "$R/logs/main_mix_%j.out" \
        "$CODE/pace/research/OB_main.sbatch")
    DEP=$DEP:$X
  fi
  A=$(OB_CODE="$CODE" sbatch --parsable --export=ALL "${COMMON[@]}" -p ice-cpu -t 0:30:00 --dependency=afterany:$DEP \
      -o "$R/logs/analysis_%j.out" "$CODE/pace/research/OB_analysis.sbatch")
  echo "$TAG $VERSION core $M ${X:+mix $X} analysis $A (limits core ${LC}m/${MC}m)" | tee -a "$R/JOBS"
else
  echo "MODE must be smoke or main"; exit 2
fi
