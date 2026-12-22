#!/bin/bash
# LM training worker: trains runs of one model from a shared, ordered run list (atomic claims, so several workers can
# share it).  MODEL, RUNLIST, ROOT, MICRO, EST, MAXRUNS, SCORE_BS, PLAN_TOK from the environment; partition, GPU type and limit from sbatch.
#SBATCH -J LM-train
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/train_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
TAG=$(git tag --points-at HEAD | grep '^research-LM-' || true)
[[ -n "$TAG" ]] || { echo "not at an LM freeze tag"; exit 3; }
echo "tag $TAG"
"$PY" -m wf.research.lm.preflight --runs "$RUNLIST" || exit 6
lm_fetch "$MODEL"
"$PY" -m wf.research.lm.train --runs "$RUNLIST" --root "$ROOT" --model "$MODEL" --base "$SNAP" --commit "$COMMIT" \
   --stop-at "$STOP_AT" --micro "$MICRO" --est "$EST" --max-runs "${MAXRUNS:-1000}" \
   --score-bs "${SCORE_BS:-128}" --plan-tok-budget "${PLAN_TOK:-32768}"
