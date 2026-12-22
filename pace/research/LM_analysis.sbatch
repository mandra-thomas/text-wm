#!/bin/bash
# LM analysis on CPU (design sections 7 and 8). ARCHIVE: the earlier studies' runs (default: the research dir on ICE).
#SBATCH -J LM-analysis
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/analysis_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
"$PY" scripts/research/LM_analysis.py --lm "$LM" --archive "${ARCHIVE:-/storage/ice1/2/1/gmat3/research}" \
    --commit "$COMMIT" --gates "$LM"/calib/gate_qwen3-8b.json "$LM"/calib/gate_olmo2-7b.json "$LM"/calib/gate_qwen3-14b.json \
    --procs 8 --out "$LM/main/analysis" --tier "${TIER:-preferred}"
