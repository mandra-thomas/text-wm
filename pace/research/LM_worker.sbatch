#!/bin/bash
# LM training worker: trains runs of one model from a shared, ordered run list (atomic claims, so several workers can
# share it).  MODEL, RUNLIST, ROOT, MICRO, EST, MAXRUNS from the environment; partition, GPU type and limit from sbatch.
#SBATCH -J LM-train
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --deadline=2026-12-16T21:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/train_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
[[ -n "$(git tag --points-at HEAD | grep '^research-LM-' || true)" ]] || { echo "not at an LM freeze tag"; exit 3; }
lm_fetch "$MODEL"
"$PY" -m wf.research.lm.train --runs "$RUNLIST" --root "$ROOT" --model "$MODEL" --base "$SNAP" --commit "$COMMIT" \
   --stop-at "$STOP_AT" --micro "$MICRO" --est "$EST" --max-runs "${MAXRUNS:-1000}"
