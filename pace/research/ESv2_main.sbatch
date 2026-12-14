#!/bin/bash
#SBATCH --job-name=ESv2-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#
# ES-v2 main training, one shard (VERSION, SHARD, SHARDS; its -t is set by ESv2_submit.sh). Refuses without a passing
# pilot decision and a passing main data gate for this version and size. Seeds of the shard in the pre-listed order,
# the arms of a seed in one block (null, legit, coupled[, both]); a seed is begun only if all its runs fit before the
# job's end; finished runs (DONE) are skipped, so a continuation resumes. Every run is scored on the neutral line only
# and keeps its bfloat16 adapter with adapter.sha256.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
check_probes
gate_pass "$R/gates/pilot.json" && gate_pass "$R/gates/data_main.json" \
  || { echo "no passing pilot decision or main data gate: no work done (nothing fetched)"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_base
END_EPOCH=$(job_end_epoch)
"$PY" -m wf.research.esv2.study main --root "$R" --version "${VERSION:?}" --shard "${SHARD:?}" --shards "${SHARDS:?}" \
    --base "$STABLE" --probes "$PROBES" --end-epoch "$END_EPOCH" < /dev/null
echo "main shard $SHARD/$SHARDS end $(date)"; du -sh "$R/runs" || true
