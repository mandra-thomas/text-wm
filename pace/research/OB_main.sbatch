#!/bin/bash
#SBATCH --job-name=OB-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# OB main (notes/research/OB_design.md, sections 7 to 9). Requires gates/cpu_gate.json and gates/smoke_gate.json to have
# passed. Seeds OB_SEEDS in order, each through every arm of OB_ARMS; a seed starts only if all its runs fit the time
# left; the platform gate after the first two seeds; complete runs are skipped, so a resubmission continues; runs/MAIN_END
# is written when the loop ends (the analysis waits for it).
source "${OB_CODE:?}/pace/research/OB_common.sh"
LOCAL=/tmp/ob_${SLURM_JOB_ID:-local}
trap 'rm -rf "$LOCAL"; true' EXIT
export XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_qwen
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
END=$(( $(job_end_epoch) - 120 ))
"$TRAIN_PY" -m wf.research.ob.driver main --root "$R" --base "$BASE" --end-epoch "$END" --arms "${OB_ARMS:?}" \
    --seeds ${OB_SEEDS:?} --max-seeds 99
