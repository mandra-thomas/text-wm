#!/bin/bash
#SBATCH --job-name=TLD-runs
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#SBATCH -t 4:00:00
#
# Low-dose privileged-share test (notes/research/theory_agent_experience.md section 7, test LD; prediction record
# notes/research/theory_ae_prediction_record_2026-12-14_lowdose.md). NOT SUBMITTED; the coordinator decides.
# 48 runs: arms M05 and M10 (5% and 10% of B2's own P episodes mixed into its S episodes), worlds LR1 and LR9,
# B2's seeds 3 to 14, with B2's frozen trainer, recipe (OLMo 2 1B, LoRA, lr 1e-3) and probe file, so that each run is
# compared with B2's own P and S runs of the same seed and world (read only from $B2R/runs).
# Seeds run in order, each with both worlds and both arms; finished runs (DONE) are skipped, so resubmitting resumes.
set -euo pipefail
B2R=/storage/ice1/2/1/gmat3/research/B2              # B2's root, read only
R=/storage/ice1/2/1/gmat3/research/TLD
CODE=$R/code                                          # clean checkout of research-B2-design-frozen-2026-12-11
THEORY=$R/theory                                      # clean checkout of research/theory-agent-experience (launcher)
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty B2 checkout"; exit 3; }
git tag --points-at HEAD | grep -qx 'research-B2-design-frozen-2026-12-11' || { echo "B2 checkout not at its freeze tag"; exit 3; }
test -z "$(git -C "$THEORY" status --porcelain)" || { echo "dirty theory checkout"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} B2 $(git rev-parse HEAD) theory $(git -C "$THEORY" rev-parse HEAD) $(date)"
PROBES=$B2R/probes/probes.jsonl
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "probe hash"; exit 3; }
LR=1e-3
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SEEDS=${SEEDS:-"3 4 5 6 7 8 9 10 11 12 13 14"}
fails=0
# reproduction check (review finding 9): B2's own S arm, seed 3, LR1, retrained here; the analysis compares its
# validation loss and excess with B2's stored run (reported, not a gate). Adapter not kept.
REPRO=$R/repro/${BASE##*/}/LR1/S/seed3
[[ -f "$REPRO/DONE" ]] || "$PY" "$THEORY/scripts/research/theory_lowdose_run.py" --out "$REPRO" --base "$BPATH" --base-id "$BASE" \
  --gen LR1 --arm S --seed 3 --probes "$PROBES" --lr "$LR" < /dev/null || echo "REPRO FAILED (reported by the analysis)"
for SEED in $SEEDS; do for GEN in LR1 LR9; do
  [[ -f "$B2R/runs/${BASE##*/}/$GEN/P/seed$SEED/DONE" && -f "$B2R/runs/${BASE##*/}/$GEN/S/seed$SEED/DONE" ]] \
    || { echo "B2 comparator runs missing for $GEN seed $SEED: skipped"; continue; }
  for ARM in M05 M10; do
    OUT=$R/runs/${BASE##*/}/$GEN/$ARM/seed$SEED
    [[ -f "$OUT/DONE" ]] && { echo "skip $OUT"; continue; }
    echo "== $(date) $GEN $ARM $SEED"
    ARGS=(--out "$OUT" --base "$BPATH" --base-id "$BASE" --gen "$GEN" --arm "$ARM" --seed "$SEED" --probes "$PROBES" --lr "$LR")
    "$PY" "$THEORY/scripts/research/theory_lowdose_run.py" "${ARGS[@]}" < /dev/null \
      || { echo "RETRY $OUT"; "$PY" "$THEORY/scripts/research/theory_lowdose_run.py" "${ARGS[@]}" < /dev/null; } \
      || { echo "FAILED $OUT"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }
  done
done; done
echo "all seeds done $(date), failed runs: $fails"
exit $(( fails > 0 ? 1 : 0 ))
