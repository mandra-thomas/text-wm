#!/bin/bash
#SBATCH --job-name=OB-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# OB contrast-blind timing smoke (notes/research/OB_design.md, section 9; at most 0.5 GPU-h: the helper sets -t 0:30).
# Trains ONLY the same-information arm S (no coupling), on the smoke seeds 1698 and 1699 (never main seeds), at the full
# recipe, and scores ONLY the practice items on the neutral line: no aligned or swapped row exists, so no goal effect or
# treatment contrast can be computed. Measures seconds per step, run time, peak memory; checks truncation and token
# straddling; reads competence (gates/smoke_gate.json). Adapters are deleted.
source "${OB_CODE:?}/pace/research/OB_common.sh"
LOCAL=/tmp/ob_${SLURM_JOB_ID:-local}
trap 'rm -rf "$LOCAL"; true' EXIT
export XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_qwen
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
END=$(( $(job_end_epoch) - 90 ))
"$TRAIN_PY" -m wf.research.ob.driver smoke --root "$R" --base "$BASE" --end-epoch "$END" \
    --fetch-record "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
