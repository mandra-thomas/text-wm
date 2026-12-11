#!/bin/bash
# Submit SI2 from the ICE checkout at the freeze tag. Two jobs: "start" (GPU) and "release" (CPU; runs after it and,
# if the stage-1 gate passed, submits the two stage-2 workers itself). At most three SI2 jobs are ever in the queue.
#   cd $R/code && R=/storage/ice1/2/1/gmat3/research/SI2 bash pace/research/SI2_submit.sh   (DRYRUN=1 prints only)
# Worst case, GPU-hours: start 1.17 + two workers of 4.33 = 9.83 of the 10 cap.
set -euo pipefail
R=${R:-/storage/ice1/2/1/gmat3/research/SI2}
run() { if [[ -n "${DRYRUN:-}" ]]; then echo "DRYRUN: STAGE=$STAGE $*" >&2; echo 1; else "$@"; fi; }
if [[ -z "${DRYRUN:-}" ]]; then                     # pre-flight: refuse rather than submit a chain that cannot work
  [[ "$(pwd -P)" == "$(cd "$R/code" && pwd -P)" ]] || { echo "run this from $R/code"; exit 1; }
  # shellcheck disable=SC1091
  source pace/research/SI2_guard.sh; si2_guard smoke || exit 1
  PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
  export PYTHONPATH=$R/code
  "$PY" scripts/research/SI2_build_probes.py --check "$R/probes/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json || exit 1
  for f in "$R"/gates/*.json "$R"/smoke/* "$R"/runs/*; do [[ -e "$f" ]] && { echo "already present: $f (not a fresh start)"; exit 1; }; done
  mkdir -p "$R/logs" "$R/gates" "$R/runs"
fi
J=pace/research/SI2_job.sbatch
A=(-A coc -q coc-ice --nice=300)
S=$(STAGE=start R=$R run sbatch --export=ALL --parsable "${A[@]}" -p ice-gpu --gres=gpu:1 \
  "--constraint=gpu-l40s|gpu-a100|gpu-h100|gpu-h200" --deadline=2026-12-15T11:30:00 -t 1:10:00 -J SI2-start \
  -o "$R/logs/start_%j.out" $J)
echo "start job: $S"
G=$(STAGE=release R=$R run sbatch --export=ALL --parsable "${A[@]}" -p ice-cpu --cpus-per-task=2 --mem=8G \
  -t 6:00:00 -J SI2-release -o "$R/logs/release_%j.out" --dependency=afterany:$S $J) \
  || { echo "release job refused; cancelling the start job"; [[ -n "${DRYRUN:-}" ]] || scancel "$S"; exit 1; }
echo "start=$S release=$G"
