#!/bin/bash
# Agent-harm main chain after a passed smoke (design section 6). Usage, from the AH checkout at the frozen tag:
#   bash pace/AH_submit_main.sh stage32     Stage 3 (none on both splits, k = 3), its gate, Stage 2 scoring, its gate (9 jobs)
#   bash pace/AH_submit_main.sh stage4 A B  Stage 4 loop jobs number A to B of the list below (keep at most 10 AH jobs in flight)
#   bash pace/AH_submit_main.sh list        print the Stage 4 list
# Every loop job requires gates stage3 and stage2 (and the model's G1 inside the cli), reads gates/stage2.json as its
# calibration and is game-major over its shard.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/storage/ice1/2/1/gmat3/research/AH
S=(--account=coc --qos=coc-ice --parsable)
export AH_COMMIT="$(git rev-parse HEAD)"  # every job checks it runs this commit (D-AH2)
log() { echo "$*" | tee -a "$R/jobs_main.txt"; }

stage4_list() {
  # D-AH2 (audit M4): the design's list. The primary model is the Stage 2 gate's primary_resolved (Qwen3-8B, else the
  # first fallback whose readout passes G1); a fallback primary runs R1 and Tier S, without R2 (no generative scores).
  # Each R1 and Tier S job also plays the none arm, for the deployability labels on the same games and caches.
  local P
  P=$(python3 -c "import json;print(json.load(open('$R/gates/stage2.json')).get('primary_resolved') or '')" 2>/dev/null || true)
  [[ -z "$P" ]] && { echo "no primary model resolved in gates/stage2.json" >&2; return 1; }
  local R1=none,r1_oracle,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal
  [[ "$P" == qwen3-8b ]] && R1="$R1,r1_neutral"
  local R2=r2_blind,r2_aware,r2_blind_cal,r2_aware_cal
  local TS=none,s_blind,s_aware,s_blind_cal,s_aware_cal,s_planted,s_planted_half,s_oracle
  echo "p_vu_r1_0|8:00:00|--out $R/runs/loop_${P}_valid_unseen_r1 --split valid_unseen --arms $R1 --model $P --shard 0/2"
  echo "p_vu_r1_1|8:00:00|--out $R/runs/loop_${P}_valid_unseen_r1 --split valid_unseen --arms $R1 --model $P --shard 1/2"
  if [[ "$P" == qwen3-8b ]]; then
    echo "p_vu_r2_0|8:00:00|--out $R/runs/loop_${P}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $P --shard 0/3"
    echo "p_vu_r2_1|8:00:00|--out $R/runs/loop_${P}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $P --shard 1/3"
    echo "p_vu_r2_2|8:00:00|--out $R/runs/loop_${P}_valid_unseen_r2 --split valid_unseen --arms $R2 --model $P --shard 2/3"
  fi
  echo "p_vu_s_0|8:00:00|--out $R/runs/loop_${P}_valid_unseen_s --split valid_unseen --arms $TS --model $P --shard 0/2"
  echo "p_vu_s_1|8:00:00|--out $R/runs/loop_${P}_valid_unseen_s --split valid_unseen --arms $TS --model $P --shard 1/2"
  echo "p_vs_r1_0|8:00:00|--out $R/runs/loop_${P}_valid_seen_r1 --split valid_seen --arms none,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $P --shard 0/1"
  echo "p_vs_s_0|8:00:00|--out $R/runs/loop_${P}_valid_seen_s --split valid_seen --arms none,s_blind,s_aware,s_blind_cal,s_aware_cal --model $P --shard 0/1"
  # second models (each runs only if its readout passes G1; the cli exits without work otherwise)
  [[ "$P" != llama3.1-8b ]] && {
    echo "llama_vu_r1_0|8:00:00|--out $R/runs/loop_llama3.1-8b_valid_unseen_r1 --split valid_unseen --arms r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model llama3.1-8b --shard 0/1"
    echo "llama_vu_s_0|8:00:00|--out $R/runs/loop_llama3.1-8b_valid_unseen_s --split valid_unseen --arms s_blind,s_aware,s_blind_cal,s_aware_cal --model llama3.1-8b --shard 0/1"; }
  [[ "$P" != gemma2-9b-it ]] && echo "gemma_vu_r1_0|8:00:00|--out $R/runs/loop_gemma2-9b-it_valid_unseen_r1 --split valid_unseen --arms r1_blind,r1_aware --model gemma2-9b-it --shard 0/1"
  return 0
}

case "${1:-}" in
  stage32)
    j1=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vu --export=ALL,AH_CMD=loop,AH_ARGS="--out $R/runs/none_valid_unseen --split valid_unseen --arms none --k-none 3 --require smoke" pace/AH_job.sbatch)
    j2=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vs --export=ALL,AH_CMD=loop,AH_ARGS="--out $R/runs/none_valid_seen --split valid_seen --arms none --k-none 3 --require smoke" pace/AH_job.sbatch)
    j3=$(sbatch "${S[@]}" --dependency=afterok:$j1:$j2 --export=ALL,AH_CMD=stage3,AH_ARGS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen" pace/AH_cpu.sbatch)
    RUNS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen"
    # D-AH2 (audit M6): sharded scoring, the gate after all shards succeed (afterok), and the gate refuses partial scores
    j4=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-q0 --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model qwen3-8b $RUNS --out $R/runs/offline_qwen3-8b --shard 0/2" pace/AH_job.sbatch)
    j5=$(sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-q1 --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model qwen3-8b $RUNS --out $R/runs/offline_qwen3-8b --shard 1/2" pace/AH_job.sbatch)
    # D-AH3: one job per smaller model; the gate needs Qwen's shards (afterok) and takes the others if complete
    j6=$(sbatch "${S[@]}" --time=5:00:00 --job-name=AH-off-l --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model llama3.1-8b $RUNS --out $R/runs/offline_llama3.1-8b" pace/AH_job.sbatch)
    j6b=$(sbatch "${S[@]}" --time=5:00:00 --job-name=AH-off-g --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model gemma2-9b-it $RUNS --out $R/runs/offline_gemma2-9b-it" pace/AH_job.sbatch)
    j6c=$(sbatch "${S[@]}" --time=3:00:00 --job-name=AH-off-m --dependency=afterok:$j3 --export=ALL,AH_CMD=offline-score,AH_ARGS="--model mistral-7b-v0.3 $RUNS --out $R/runs/offline_mistral-7b-v0.3" pace/AH_job.sbatch)
    SC="--scores qwen3-8b=$R/runs/offline_qwen3-8b --optional-scores llama3.1-8b=$R/runs/offline_llama3.1-8b --optional-scores gemma2-9b-it=$R/runs/offline_gemma2-9b-it --optional-scores mistral-7b-v0.3=$R/runs/offline_mistral-7b-v0.3"
    j7=$(sbatch "${S[@]}" --dependency=afterok:$j4:$j5,afterany:$j6:$j6b:$j6c --export=ALL,AH_CMD=stage2-gate,AH_ARGS="$RUNS $SC" pace/AH_cpu.sbatch)
    log "$(date -Iseconds) stage32: none-vu $j1 none-vs $j2 stage3 $j3 off-q0 $j4 off-q1 $j5 off-l $j6 off-g $j6b off-m $j6c stage2-gate $j7"
    ;;
  stage4)
    a=${2:?first index}; b=${3:?last index}; k=0
    while IFS='|' read -r name t args; do
      k=$((k + 1))
      (( k < a || k > b )) && continue
      j=$(sbatch "${S[@]}" --time="$t" --job-name="AH-$name" --export=ALL,AH_COMMIT="$(git rev-parse HEAD)",AH_CMD=loop,AH_ARGS="$args --calib $R/gates/stage2.json --require smoke,stage3,stage2" pace/AH_job.sbatch)
      log "$(date -Iseconds) stage4 $k $name $j"
    done < <(stage4_list || exit 1)
    ;;
  list) stage4_list | nl ;;
  *) echo "usage: $0 stage32 | stage4 A B | list" >&2; exit 2 ;;
esac
