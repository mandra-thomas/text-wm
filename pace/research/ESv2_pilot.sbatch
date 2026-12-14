#!/bin/bash
#SBATCH --job-name=ESv2-pilot
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#
# ES-v2 contrast-blind pilot = the timing and competence smoke (design section 5; notes/research/ESv2_pipeline.md
# section 7). SIZE=40000 (or 80000, only after 40,000 failed). The null arm only, pilot seeds 1790-1793, scored on the
# neutral line only (no aligned or other row exists anywhere); adapters deleted. Writes gates/pilot_n<SIZE>.json (the
# pilot rule's inputs and verdict), gates/timing_pilot_n<SIZE>.json (seconds per step, wall time per run, scoring time,
# peak memory) and gates/pilot.json (the decision). Its -t is set by ESv2_submit.sh.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
check_probes
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
gate_pass "$R/gates/data_pilot.json" || { echo "pilot data gate absent or failed: no work done"; exit 3; }
fetch_base
END_EPOCH=$(job_end_epoch)
"$PY" -m wf.research.esv2.study pilot --root "$R" --size "${SIZE:?}" --base "$STABLE" --probes "$PROBES" \
    --end-epoch "$END_EPOCH" < /dev/null
cat "$R/gates/pilot.json" 2>/dev/null || true; echo
cat "$R/gates/timing_pilot_n$SIZE.json" 2>/dev/null | head -c 2000 || true; echo
echo "pilot end $(date)"
