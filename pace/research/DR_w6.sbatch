#!/bin/bash
#SBATCH --job-name=DR-w6
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#
# DR on W6's from-scratch platform, CPU only (notes/research/DR_design.md, section 7). Submitted by DR_submit.sh.
#   1. seeds 0 and 1, all five arms; competence gate (no goal effect computed). A failure stops this platform.
#   2. seeds 2 to 29.
#   3. analysis of this platform (its own primary family), written to $R/w6/analysis/.
# Finished runs (DONE) are skipped, so resubmitting resumes.
set -uo pipefail
R=/storage/ice1/2/1/gmat3/research/DR
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$CODE" || exit 2
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG"
PROBES=$R/probes/probes.jsonl
REFS=$R/refs/DR_refs.json
W=$R/w6
mkdir -p "$W/runs" "$W/analysis"
CFG=$(grep -v '^#' pace/research/DR_w6_config.txt)  # "N_TRAIN STEPS LR INIT", fixed before the freeze from sizing
read -r N STEPS LRW INIT <<< "$CFG"
echo "W6 configuration: $N episodes, $STEPS steps, learning rate $LRW, start $INIT"
RUNS=$W/runs/n${N}_s${STEPS}_lr$("$PY" -c "print(f'{float(\"$LRW\"):g}')")_$INIT
echo "$RUNS" > "$W/RUNS_DIR"                          # written first, so a failed job still leaves it for the analysis
mk() { for s in $(seq $1 $2); do for a in rm1 rmh r0 rph rp1; do echo "$a $s $N $STEPS $LRW $INIT"; done; done; }
mk 0 1 > "$W/runlist_gate.txt"; mk 2 29 > "$W/runlist_main.txt"
"$PY" -m wf.research.dr.w6run --runlist "$W/runlist_gate.txt" --outroot "$W/runs" --probes "$PROBES" --workers 10
if [[ ! -f "$W/gate.json" ]]; then
  grc=0; "$PY" scripts/research/DR_analysis.py competence-gate "$RUNS" "$PROBES" "$W/gate.json" --seeds 0 1 || grc=$?
  [[ $grc == 2 || ! -f "$W/gate.json" ]] && { echo "competence gate incomplete (infrastructure): no verdict written"; exit 1; }
fi
if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$W/gate.json')).get('pass') is True else 1)"; then
  "$PY" -m wf.research.dr.w6run --runlist "$W/runlist_main.txt" --outroot "$W/runs" --probes "$PROBES" --workers 24 \
      --gate "$W/gate.json"
else
  echo "competence gate did not pass: no further training on this platform"
fi
# this platform's analysis is written by the final analysis job (DR_analysis.sbatch), after OLMo training has ended
du -sh "$W"
