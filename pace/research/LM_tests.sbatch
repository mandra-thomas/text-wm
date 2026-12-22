#!/bin/bash
#SBATCH -J LM-tests
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 0:30:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/tests_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
"$PY" -m pytest -q -p no:cacheprovider ${TESTS:-tests/research/test_LM.py tests/research/test_LM_analysis.py}
