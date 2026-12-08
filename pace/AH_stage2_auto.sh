#!/bin/bash
# D-AH6: run inside a CPU job after every Stage 2 scoring job has ended (afterany). If Llama's or Gemma's scores are
# incomplete and that model was not resubmitted yet, resubmit its scoring job once and a new copy of this step after it;
# if it is incomplete after the resubmission, it is recorded "unavailable (job failure)" and the gate is written with
# the remaining candidates. Qwen's scores must be complete (otherwise no gate is written and the step stops).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/AH
RUNS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen"
SC="--scores qwen3-8b=$R/runs/offline_qwen3-8b --scores llama3.1-8b=$R/runs/offline_llama3.1-8b --scores gemma2-9b-it=$R/runs/offline_gemma2-9b-it"
INC=$(python -m wf.agent_harm.cli stage2-status $RUNS $SC)
echo "incomplete: ${INC:-none}"
if echo "$INC" | grep -qx qwen3-8b; then echo "Qwen3-8B scores incomplete: no gate (resubmit its shards by hand, deviation log)" >&2; exit 2; fi
UNAV=""; RESUB=""
for m in llama3.1-8b gemma2-9b-it; do
  if echo "$INC" | grep -qx "$m"; then
    if [[ -f "$R/runs/offline_$m/RESUBMITTED" ]]; then UNAV="${UNAV:+$UNAV,}$m"
    else
      t=$([[ $m == gemma2-9b-it ]] && echo 8:00:00 || echo 7:00:00)
      j=$(AH_COMMIT=$(git rev-parse HEAD) AH_CMD=offline-score AH_ARGS="--model $m $RUNS --out $R/runs/offline_$m" sbatch --account=coc --qos=coc-ice --parsable --time=$t --job-name=AH-off-re-$m --export=ALL pace/AH_job.sbatch)
      echo "$j $(date -Iseconds)" > "$R/runs/offline_$m/RESUBMITTED"; RESUB="${RESUB:+$RESUB:}$j"
    fi
  fi
done
if [[ -n "$RESUB" ]]; then
  k=$(AH_COMMIT=$(git rev-parse HEAD) AH_CMD=stage2-auto sbatch --account=coc --qos=coc-ice --parsable --dependency=afterany:$RESUB --export=ALL pace/AH_cpu.sbatch)
  echo "resubmitted $RESUB; gate step $k" | tee -a "$R/jobs_main.txt"; exit 0
fi
python -m wf.agent_harm.cli stage2-gate --root "$R" $RUNS $SC --optional-scores mistral-7b-v0.3=$R/runs/offline_mistral-7b-v0.3 ${UNAV:+--unavailable $UNAV}
