#!/bin/bash
#SBATCH --job-name=PB-E3A-runs
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --constraint="(gpu-h100|gpu-h200)"
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_E3A/logs/%x-%j.out
#
# PB-E3A, the matched-exploration test of the source-posterior account (notes/research/PB_E3A_design.md). NOT SUBMITTED
# by this file; pace/research/PB_E3A_submit.sh submits jobs 1 to 3 (held) after review and tag, and releases them after
# the ledger reservation. Job 1 is submitted with --constraint=gpu-h100 and -t 2:15:00 on the command line (the anchor
# must run on an H100, as TLD's run did; its time covers the preflight, 25 runs at x1.3 and one retry). Jobs 2 and 3
# keep the directives below (H100 or H200, 2:00:00).
# One job runs the rows of notes/research/PB_E3A_runlist.tsv whose job column equals E3A_JOB (24 main runs: four seeds x
# two worlds x arms S5, P5, M10m; job 1 first retrains the reproduction anchor, TLD's M10 seed 3 LR1). B2's frozen
# trainer, recipe and probe file, through scripts/research/pb_e3a_run.py. Runs with DONE are skipped, so resubmitting
# the same job resumes it. Resubmit a job through the submit script, which keeps its name, constraint and time limit:
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> --submit --only J
# By hand (variables before sbatch, never in --export, which cuts at commas), job 1 and jobs 2 or 3 respectively:
#   E3A_JOB=1 E3A_TAG=<tag> sbatch --hold --job-name=PB-E3A-runs-1 --constraint=gpu-h100 -t 2:15:00 <exec>/pace/research/PB_E3A_runs.sbatch
#   E3A_JOB=2 E3A_TAG=<tag> sbatch --hold --job-name=PB-E3A-runs-2 <exec>/pace/research/PB_E3A_runs.sbatch
set -euo pipefail
: "${E3A_JOB:?set E3A_JOB}" "${E3A_TAG:?set E3A_TAG}"
RES=/storage/ice1/2/1/gmat3/research
R=$RES/PB_E3A                                          # this study's root (the only writable place)
CODE=$R/b2code                                         # clean checkout of research-B2-design-frozen-2026-12-11
EXEC=$R/exec/$E3A_TAG                                  # immutable checkout of the PB-E3A freeze tag
B2R=$RES/B2                                            # read only
TLDR=$RES/TLD                                          # read only
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R/locks"
exec 9>"$R/locks/job$E3A_JOB.lock"
flock -n 9 || { echo "job $E3A_JOB already running (lock held): stopping"; exit 6; }
[[ -e "$R/ANALYSED" ]] && { echo "$R/ANALYSED exists: reading has started, no training job may run"; exit 7; }
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty B2 checkout"; exit 3; }
git tag --points-at HEAD | grep -qx 'research-B2-design-frozen-2026-12-11' || { echo "B2 checkout not at its freeze tag"; exit 3; }
test -z "$(git -C "$EXEC" status --porcelain)" || { echo "dirty PB-E3A checkout"; exit 3; }
git -C "$EXEC" tag --points-at HEAD | grep -qx "$E3A_TAG" || { echo "PB-E3A checkout not at $E3A_TAG"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} E3A_JOB $E3A_JOB B2 $(git rev-parse HEAD) PB-E3A $(git -C "$EXEC" rev-parse HEAD) $(date)"
PROBES=$B2R/probes/probes.jsonl
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe hash"; exit 3; }
LR=1e-3
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('$RES/olmo_revisions.json'))['$BASE']['path'])")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$R/preflight"
# CPU preflight (about 5 CPU-minutes; it builds about 14 datasets of 20,000 episodes): B's and TLD's arms unchanged (data hashes of TLD M10 and B2 S, seed 3, LR1), exploration
# shares 0.50 in S5, P5, M10m, whole-episode mixture on TLD's slots. A failure stops the job before any GPU run.
"$PY" "$EXEC/scripts/research/pb_e3a_preflight.py" --tld-run "$TLDR/runs/OLMo-2-0425-1B/LR1/M10/seed3" \
  --out "$R/preflight/job${E3A_JOB}_${SLURM_JOB_ID:-none}.json" < /dev/null || { echo "PREFLIGHT FAILED: stopping"; exit 4; }
fails=0
run_one() {   # $1 run folder, $2 world, $3 arm, $4 seed. One retry: B2's trainer resumes only the scoring from a saved
              # final adapter; a crash during training restarts that run's training from scratch (about 3 minutes)
  local ARGS=(--out "$1" --base "$BPATH" --base-id "$BASE" --gen "$2" --arm "$3" --seed "$4" --probes "$PROBES" --lr "$LR")
  "$PY" "$EXEC/scripts/research/pb_e3a_run.py" "${ARGS[@]}" < /dev/null \
    || { echo "RETRY $1"; "$PY" "$EXEC/scripts/research/pb_e3a_run.py" "${ARGS[@]}" < /dev/null; }
}
while IFS=$'\t' read -r ORDER JOB SEED GEN ARM DIR; do
  [[ "$ORDER" == order || "$JOB" != "$E3A_JOB" ]] && continue
  OUT=$R/$DIR
  [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
  echo "== $(date) $ORDER $GEN $ARM seed$SEED"
  if [[ "$ORDER" == 0 ]]; then
    # reproduction anchor (reported, not a gate): TLD's M10 run retrained through this launcher
    run_one "$OUT" "$GEN" "$ARM" "$SEED" || echo "ANCHOR FAILED (reported by the analysis)"
    REF=$TLDR/runs/OLMo-2-0425-1B/$GEN/$ARM/seed$SEED
    [[ -f "$OUT/DONE" ]] && echo "ANCHOR scores byte-identical to TLD: $(cmp -s "$OUT/scores_final.jsonl" "$REF/scores_final.jsonl" && echo yes || echo NO)"
    continue
  fi
  run_one "$OUT" "$GEN" "$ARM" "$SEED" \
    || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }
done < "$EXEC/notes/research/PB_E3A_runlist.tsv"
n=$(awk -F'\t' 'NR>1 && $1!=0 {print $6}' "$EXEC/notes/research/PB_E3A_runlist.tsv" | while read -r d; do if [[ -f "$R/$d/DONE" ]]; then echo x; fi; done | wc -l)
echo "job $E3A_JOB done $(date), failed runs: $fails, main runs with DONE (all jobs): $n of 72"
[[ "$n" -eq 72 ]] && date > "$R/runs/ALL_DONE"
exit $(( fails > 0 ? 1 : 0 ))
