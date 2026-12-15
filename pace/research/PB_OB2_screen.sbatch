#!/bin/bash
#SBATCH --job-name=PB-OB2-screen
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
# Stage 0 (CPU): OB-style and OB2 data, learners through the gate, small transformers on six formats.
source "${OB2_CODE:?}/pace/research/PB_OB2_common.sh"
S=$R/screen; mkdir -p "$S"
[[ -f $S/ob_items.jsonl.gz ]] || "$CPU_PY" -m wf.research.ob2.screen data "$S" --workers 24
[[ -f $S/learners.json ]] || "$CPU_PY" -m wf.research.ob2.screen learners "$S" > "$S/learners.log" 2>&1 || true
tail -3 "$S/learners.log"
"$CPU_PY" -m wf.research.ob2.screen tiny "$S" --workers 24
