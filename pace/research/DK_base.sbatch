#!/bin/bash
#SBATCH --job-name=DK-base
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --nice=300
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DK/logs/%x-%j.out
# Untrained OLMo 2 1B on B2's probe file (bal, twin, int; both generators), CPU float32, B's frozen scorer.
# Resumes per row; a resubmission continues where the last one stopped.
source /storage/ice1/2/1/gmat3/research/DK/code/pace/research/DK_env.sh
# the backbone snapshot B2 trained from, read from B2's own run record (argv after --base)
SNAP=$("$PY" -c "import json,sys; a=json.load(open('$B2/runs/OLMo-2-0425-1B/LR1/P/seed3/run_meta.json'))['argv']; print(a[a.index('--base')+1])")
[[ -d "$SNAP" ]] || { echo "backbone snapshot $SNAP not found"; exit 2; }
echo "backbone snapshot (from B2 run_meta) $SNAP"
[[ -f $OUT/base/DONE ]] && { echo "already done"; exit 0; }
export PYTHONPATH=$CODE
"$PY" scripts/research/DK_base_score.py --base "$SNAP" --probes "$B2/probes/probes.jsonl" --out "$OUT/base" --threads "$SLURM_CPUS_PER_TASK"
rc=$?; echo "=== END rc=$rc $(date)"; exit $rc
