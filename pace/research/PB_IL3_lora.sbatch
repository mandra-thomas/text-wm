#!/bin/bash
#SBATCH --job-name=PB-IL3-lora
#SBATCH -A coc -q coc-ice --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=48G --nice=2000 --deadline=2026-12-16T21:00:00
#SBATCH --no-requeue --output=/storage/ice1/2/1/gmat3/research/PB_IL3/logs/%x_%j.out
# sbatch [partition, gpu, time, name] PB_IL3_lora.sbatch CODE PLAN OUTDIR ; resumable: submit the same command again
source "$1/pace/research/PB_IL3_env.sh" "$1"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
BASE=$($PY -c 'import json; print(json.load(open("/storage/ice1/2/1/gmat3/research/olmo_revisions.json"))["allenai/OLMo-2-0425-1B"]["path"])')
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
(( $(du -sm $ROOT | cut -f1) < 1350 )) || { echo "storage limit"; exit 1; }
rc=0; $PY -m wf.research.il3.lora --plan "$2" --out "$3" --base "$BASE" --stop-at $STOP_AT || rc=$?
echo "=== END rc=$rc $(date) elapsed ${SECONDS}s"; exit $rc
