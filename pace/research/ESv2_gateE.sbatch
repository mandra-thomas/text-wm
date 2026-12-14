#!/bin/bash
#SBATCH --job-name=ESv2-gateE
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#
# ES-v2 Gate E (design section 5), CPU, after the main shards. Reads only the end-of-training NEUTRAL scores (no aligned
# or other score exists yet); writes gates/gate_E.json and its SHA-256 once, never recomputed. Without FINAL=1 every
# planned seed must have finished (else gates/gate_E_status.json "incomplete", exit 4, and goal-line scoring does not
# start); the one continuation sets FINAL=1 and uses the seeds whose every arm finished. Also writes the manifest of
# every kept adapter (runs/ADAPTERS.sha256). Exit 10 when part 1 failed: the scoring job (afterok) is then cancelled.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
( cd "$R/runs" && find . -path '*adapter_final_bf16/adapter_model.safetensors' -print0 | sort -z \
    | xargs -0 -r sha256sum > ADAPTERS.sha256 ) || true
ARGS=(); [[ "${FINAL:-0}" == 1 ]] && ARGS=(--final)
"$PY" -m wf.research.esv2.study gate-e --root "$R" ${ARGS[@]+"${ARGS[@]}"}
