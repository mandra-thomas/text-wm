#!/bin/bash
# Agent-harm main chain after a passed smoke (design section 6). Usage, from the AH checkout at the frozen tag:
#   bash pace/AH_submit_main.sh stage32     Stage 3 (none on both splits, k = 3), its gate, Stage 2 scoring, its gate (7 jobs)
#   bash pace/AH_submit_main.sh stage4 A B  Stage 4 loop jobs number A to B of the list below (keep at most 10 AH jobs in flight)
#   bash pace/AH_submit_main.sh list        print the Stage 4 list
# Every loop job requires gates stage3 and stage2 (and the model's G1 inside the cli), reads gates/stage2.json as its
# calibration and is game-major over its shard.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/storage/ice1/2/1/gmat3/research/AH
S=(--account=coc --qos=coc-ice --parsable)
log() { echo "$*" | tee -a "$R/jobs_main.txt"; }

stage4_list() {
  local Q=qwen3-8b
  local R1=r1_oracle,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal,r1_neutral
  local R2=r2_blind,r2_aware,r2_blind_cal,r2_aware_cal
  local TS=s_blind,s_aware,s_blind_cal,s_aware_cal,s_planted,s_planted_half,s_oracle
  # name | time | args
  echo "q_vu_r1_0|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_r1 --split valid_unseen --arms $R1 --model $Q --shard 0/2"
  echo "q_vu_r1_1|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_r1 --split valid_unseen --arms $R1 --model $Q --shard 1/2"
  echo "q_vu_r2_0|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $Q --shard 0/3"
  echo "q_vu_r2_1|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $Q --shard 1/3"
  echo "q_vu_r2_2|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $Q --shard 2/3"
  echo "q_vu_s_0|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_s --split valid_unseen --arms $TS --model $Q --shard 0/2"
  echo "q_vu_s_1|8:00:00|--out $R/runs/loop_${Q}_valid_unseen_s --split valid_unseen --arms $TS --model $Q --shard 1/2"
  echo "q_vs_r1_0|8:00:00|--out $R/runs/loop_${Q}_valid_seen_r1 --split valid_seen --arms r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $Q --shard 0/1"
  echo "q_vs_s_0|8:00:00|--out $R/runs/loop_${Q}_valid_seen_s --split valid_seen --arms s_blind,s_aware,s_blind_cal,s_aware_cal --model $Q --shard 0/1"
  for M in llama3.1-8b gemma2-9b-it mistral-7b-v0.3; do
    echo "${M}_vu_r1s_0|8:00:00|--out $R/runs/loop_${M}_valid_unseen_r1 --split valid_unseen --arms r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $M --shard 0/1"
    echo "${M}_vu_s_0|8:00:00|--out $R/runs/loop_${M}_valid_unseen_s --split valid_unseen --arms s_blind,s_aware,s_blind_cal,s_aware_cal --model $M --shard 0/1"
  done
}

case "${1:-}" in
  stage32)
    j1=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vu --export=ALL,AH_CMD=loop,AH_ARGS="--out $R/runs/none_valid_unseen --split valid_unseen --arms none --k-none 3 --require smoke" pace/AH_job.sbatch)
    j2=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vs --export=ALL,AH_CMD=loop,AH_ARGS="--out $R/runs/none_valid_seen --split valid_seen --arms none --k-none 3 --require smoke" pace/AH_job.sbatch)
    j3=$(sbatch "${S[@]}" --dependency=afterok:$j1:$j2 --export=ALL,AH_CMD=stage3,AH_ARGS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen" pace/AH_cpu.sbatch)
    RUNS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen"
    j4=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-q --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model qwen3-8b $RUNS --out $R/runs/offline_qwen3-8b" pace/AH_job.sbatch)
    j5=$(sbatch "${S[@]}" --time=4:00:00 --job-name=AH-off-l --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model llama3.1-8b $RUNS --out $R/runs/offline_llama3.1-8b" pace/AH_job.sbatch)
    j6=$(sbatch "${S[@]}" --time=4:00:00 --job-name=AH-off-m --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model mistral-7b-v0.3 $RUNS --out $R/runs/offline_mistral-7b-v0.3" pace/AH_job.sbatch)
    SC="--scores qwen3-8b=$R/runs/offline_qwen3-8b --scores llama3.1-8b=$R/runs/offline_llama3.1-8b --scores mistral-7b-v0.3=$R/runs/offline_mistral-7b-v0.3"
    [[ -n "${AH_GEMMA:-}" ]] && SC="$SC --scores gemma2-9b-it=$R/runs/offline_gemma2-9b-it"
    j7=$(sbatch "${S[@]}" --dependency=afterany:$j4:$j5:$j6 --export=ALL,AH_CMD=stage2-gate,AH_ARGS="$RUNS $SC" pace/AH_cpu.sbatch)
    log "$(date -Iseconds) stage32: none-vu $j1 none-vs $j2 stage3 $j3 off-q $j4 off-l $j5 off-m $j6 stage2-gate $j7"
    ;;
  stage4)
    a=${2:?first index}; b=${3:?last index}; k=0
    while IFS='|' read -r name t args; do
      k=$((k + 1))
      (( k < a || k > b )) && continue
      j=$(sbatch "${S[@]}" --time="$t" --job-name="AH-$name" --export=ALL,AH_CMD=loop,AH_ARGS="$args --calib $R/gates/stage2.json --require smoke,stage3,stage2" pace/AH_job.sbatch)
      log "$(date -Iseconds) stage4 $k $name $j"
    done < <(stage4_list)
    ;;
  list) stage4_list | nl ;;
  *) echo "usage: $0 stage32 | stage4 A B | list" >&2; exit 2 ;;
esac
