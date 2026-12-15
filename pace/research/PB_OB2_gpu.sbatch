#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
# PB-OB2 GPU work. MODE=calibrate (uncoupled arm, competence only) or MODE=main with OB2_SEEDS and OB2_ARMS.
source "${OB2_CODE:?}/pace/research/PB_OB2_common.sh"
tag_check
LOCAL=/tmp/pbob2_${SLURM_JOB_ID:-local}; trap 'rm -rf "$LOCAL"; true' EXIT
export HF_HOME=$LOCAL/hf XDG_CACHE_HOME=$LOCAL/xdg TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=6
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_qwen
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
END=$(( $(job_end_epoch) - 120 ))
extra=(); [[ "${MODE:?}" == main ]] && extra=(--seeds ${OB2_SEEDS:?} --arms ${OB2_ARMS:?})
"$TRAIN_PY" -u -m wf.research.ob2.train "$MODE" --root "$R" --base "$BASE" --end-epoch "$END" "${extra[@]}"
echo "end $(date)"
