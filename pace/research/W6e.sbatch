#!/bin/bash
#SBATCH --job-name=W6e
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=6:00:00
#SBATCH --nice=600
#SBATCH --no-requeue
#SBATCH --deadline=2026-12-16T06:00:00
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W6/logs/%x-%j.out
#
# W6e, the whole study on one CPU node (notes/research/W6e_design.md, section 13). Submitted twice, with a deadline:
#   J=$(sbatch --parsable --deadline=2026-12-16T06:00:00 pace/research/W6e.sbatch) &&
#   sbatch --dependency=afterany:$J --deadline=2026-12-16T06:00:00 pace/research/W6e.sbatch
# The second job continues whatever a time limit, a node failure or a crashed run left, and exits at once if nothing is.
set -uo pipefail
BASE=${W6E_BASE:-/storage/ice1/2/1/gmat3/research/W6/e}
CODE=$BASE/code; OUT=$BASE/out
PY=${PY:-/storage/ice1/2/1/gmat3/envs/train/bin/python}
B_PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
W=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=$CODE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE" || exit 2
HEAD=$(git rev-parse HEAD) || exit 2
git tag --points-at HEAD | grep -q '^research-W6e-design-frozen-' || { echo "HEAD is not at a frozen W6e tag: no work done"; exit 3; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty checkout: no work done"; exit 3; }
mkdir -p "$OUT"
[[ -f "$OUT/COMMIT" ]] || echo "$HEAD" > "$OUT/COMMIT"
[[ "$(cat "$OUT/COMMIT")" == "$HEAD" ]] || { echo "out/ belongs to another commit: no work done"; exit 4; }
say() { echo "[W6e $(date '+%m-%d %H:%M:%S')] $*"; }
[[ -f "$OUT/PIPELINE_COMPLETE" ]] && { say "already complete"; exit 0; }
[[ -f "$OUT/STOPPED" ]] && { say "stopped by the starting-model gate: $(cat "$OUT/STOPPED")"; exit 0; }
say "job ${SLURM_JOB_ID:-none} on $(hostname) commit $HEAD; B probes $(sha256sum "$B_PROBES" | cut -c1-16)"
left=0                                                   # 1: something is left for the second job to try again
[[ -f "$OUT/probes.jsonl" ]] || "$PY" -m wf.research.w6e.run probes --out "$OUT" --probes "$B_PROBES"
say "probes: $(wc -l < "$OUT/probes.jsonl") records, sha $(sha256sum "$OUT/probes.jsonl" | cut -c1-16)"
"$PY" -m wf.research.w6e.run pre --out "$OUT" --workers "$W"; say "starting models: exit $?"
"$PY" scripts/research/W6e_analysis.py --out "$OUT" --workers "$W" --starts; rc=$?
case $rc in
  0)  "$PY" -m wf.research.w6e.run train --out "$OUT" --workers "$W" || left=1; say "training: left=$left" ;;
  10) say "fewer than 54 of 60 starting models are competent: the study stops here"
      echo "fewer than 54 competent starting models" > "$OUT/STOPPED" ;;
  *)  left=1; say "the starting models are incomplete (exit $rc)" ;;
esac
"$PY" scripts/research/W6e_analysis.py --out "$OUT" --workers "$W" || left=1
[[ $left == 0 ]] && touch "$OUT/PIPELINE_COMPLETE"
du -sh "$BASE" 2>/dev/null || true
say "complete: $([[ -f "$OUT/PIPELINE_COMPLETE" ]] && echo yes || echo no)"
