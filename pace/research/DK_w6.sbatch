#!/bin/bash
#SBATCH --job-name=DK-w6
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --nice=300
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DK/logs/%x-%j.out
# W6's saved models re-scored on W6's post hoc twins under three task lines; start models on both generators; W6's
# per-file reading of the stored step curves. W6's code is imported from an export of 73a6288 (read-only).
source /storage/ice1/2/1/gmat3/research/DK/code/pace/research/DK_env.sh
[[ -f $OUT/w6/DONE ]] && { echo "already done"; exit 0; }
echo "W6 source $(cat $W6SRC/EXPORT_COMMIT 2>/dev/null) (checked by the script)"; echo "W6 probes $(sha256sum /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl)"
PYTHONPATH=$W6SRC "$PY" scripts/research/DK_w6_extract.py --w6src "$W6SRC" --runs "$W6/out/runs" \
  --probes /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl --out "$OUT/w6" --workers "$SLURM_CPUS_PER_TASK"
rc=$?; echo "=== END rc=$rc $(date)"; exit $rc
