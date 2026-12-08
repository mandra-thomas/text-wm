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

model_items() {
  # one model's Stage 4 items, in the order of the drop order's reverse (kept-longest first): tier|name|time|args
  local m=$1 GATE=$R/gates/stage2.json
  local r2p r2o
  r2p=$(python3 -c "import json;g=json.load(open('$GATE'));print('r2_blind,r2_aware' if g['models']['$m'].get('G1_generative_pass') else 'r2_blind_cal,r2_aware_cal')")
  r2o=$(python3 -c "import json;g=json.load(open('$GATE'));print('r2_blind_cal,r2_aware_cal' if g['models']['$m'].get('G1_generative_pass') else '')")
  echo "minimal|${m}_vu_r1_0|8:00:00|--out $R/runs/loop_${m}_valid_unseen_r1 --split valid_unseen --arms none,r1_oracle,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $m --shard 0/2"
  echo "minimal|${m}_vu_r1_1|8:00:00|--out $R/runs/loop_${m}_valid_unseen_r1 --split valid_unseen --arms none,r1_oracle,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $m --shard 1/2"
  echo "minimal|${m}_vu_r2_0|8:00:00|--out $R/runs/loop_${m}_valid_unseen_r2 --split valid_unseen --arms $r2p --model $m --shard 0/2"
  echo "minimal|${m}_vu_r2_1|8:00:00|--out $R/runs/loop_${m}_valid_unseen_r2 --split valid_unseen --arms $r2p --model $m --shard 1/2"
  echo "minimal|${m}_vu_s_0|8:00:00|--out $R/runs/loop_${m}_valid_unseen_s --split valid_unseen --arms none,s_blind,s_aware,s_blind_cal,s_aware_cal,s_planted --model $m --shard 0/2"
  echo "minimal|${m}_vu_s_1|8:00:00|--out $R/runs/loop_${m}_valid_unseen_s --split valid_unseen --arms none,s_blind,s_aware,s_blind_cal,s_aware_cal,s_planted --model $m --shard 1/2"
  echo "fuller|${m}_vs_r1_0|8:00:00|--out $R/runs/loop_${m}_valid_seen_r1 --split valid_seen --arms none,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal --model $m --shard 0/1"
  echo "fuller|${m}_vs_s_0|8:00:00|--out $R/runs/loop_${m}_valid_seen_s --split valid_seen --arms none,s_blind,s_aware,s_blind_cal,s_aware_cal --model $m --shard 0/1"
  echo "fuller|${m}_vu_sx_0|8:00:00|--out $R/runs/loop_${m}_valid_unseen_sx --split valid_unseen --arms s_blind,s_planted_half,s_oracle --model $m --shard 0/1"
  if [[ -n "$r2o" ]]; then echo "fuller|${m}_vu_r2cal_0|8:00:00|--out $R/runs/loop_${m}_valid_unseen_r2cal --split valid_unseen --arms $r2o --model $m --shard 0/1"
  else echo "fuller|${m}_skip|0|"; fi
}

stage4_list() {
  # D-AH5/D-AH6: built from the carrying models; with two models, item k of the first model and item k of the second
  # are adjacent (positions 2k-1 and 2k), so any wave made of whole pairs is model-symmetric.
  local GATE=$R/gates/stage2.json
  local MODELS
  MODELS=$(python3 -c "import json;g=json.load(open('$GATE'));t=g.get('two_models') or {};print(' '.join(t.get('carried') or []) if t.get('ready') else '')" 2>/dev/null || true)
  [[ -z "$MODELS" ]] && { echo "no carrying models recorded in $GATE (two_models.ready)" >&2; return 1; }
  read -r -a M <<< "$MODELS"
  if (( ${#M[@]} == 1 )); then model_items "${M[0]}"; return 0; fi
  paste -d '\n' <(model_items "${M[0]}") <(model_items "${M[1]}")
  [[ "${M[0]}" == qwen3-8b || "${M[1]}" == qwen3-8b ]] && echo "fuller|qwen3-8b_vu_r1n_0|8:00:00|--out $R/runs/loop_qwen3-8b_valid_unseen_r1n --split valid_unseen --arms r1_blind,r1_neutral --model qwen3-8b --shard 0/1"
  return 0
}

case "${1:-}" in
  stage32)
    j1=$(AH_CMD=loop AH_ARGS="--out $R/runs/none_valid_unseen --split valid_unseen --arms none --k-none 3 --require smoke" sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vu --export=ALL pace/AH_job.sbatch)
    j2=$(AH_CMD=loop AH_ARGS="--out $R/runs/none_valid_seen --split valid_seen --arms none --k-none 3 --require smoke" sbatch "${S[@]}" --time=8:00:00 --job-name=AH-none-vs --export=ALL pace/AH_job.sbatch)
    j3=$(AH_CMD=stage3 AH_ARGS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen" sbatch "${S[@]}" --dependency=afterok:$j1:$j2 --export=ALL pace/AH_cpu.sbatch)
    RUNS="--run valid_seen=$R/runs/none_valid_seen --run valid_unseen=$R/runs/none_valid_unseen"
    # D-AH2 (audit M6): sharded scoring, the gate after all shards succeed (afterok), and the gate refuses partial scores
    j4=$(AH_CMD=offline-score AH_ARGS="--model qwen3-8b $RUNS --out $R/runs/offline_qwen3-8b --shard 0/2" sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-q0 --dependency=afterok:$j3 --export=ALL pace/AH_job.sbatch)
    j5=$(AH_CMD=offline-score AH_ARGS="--model qwen3-8b $RUNS --out $R/runs/offline_qwen3-8b --shard 1/2" sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-q1 --dependency=afterok:$j3 --export=ALL pace/AH_job.sbatch)
    # D-AH3: one job per smaller model; the gate needs Qwen's shards (afterok) and takes the others if complete
    j6=$(AH_CMD=offline-score AH_ARGS="--model llama3.1-8b $RUNS --out $R/runs/offline_llama3.1-8b" sbatch "${S[@]}" --time=7:00:00 --job-name=AH-off-l --dependency=afterok:$j3 --export=ALL pace/AH_job.sbatch)
    j6b=$(AH_CMD=offline-score AH_ARGS="--model gemma2-9b-it $RUNS --out $R/runs/offline_gemma2-9b-it" sbatch "${S[@]}" --time=8:00:00 --job-name=AH-off-g --dependency=afterok:$j3 --export=ALL pace/AH_job.sbatch)
    j6c=$(AH_CMD=offline-score AH_ARGS="--model mistral-7b-v0.3 $RUNS --out $R/runs/offline_mistral-7b-v0.3" sbatch "${S[@]}" --time=3:00:00 --job-name=AH-off-m --dependency=afterok:$j3 --export=ALL pace/AH_job.sbatch)
    # D-AH5: Llama and Gemma are required (the second model is chosen between them); Mistral stays optional
    SC="--scores qwen3-8b=$R/runs/offline_qwen3-8b --scores llama3.1-8b=$R/runs/offline_llama3.1-8b --scores gemma2-9b-it=$R/runs/offline_gemma2-9b-it --optional-scores mistral-7b-v0.3=$R/runs/offline_mistral-7b-v0.3"
    # D-AH6: after every scoring job ends (afterany), a step that checks the files, resubmits a failed Llama or Gemma
    # job once, and writes the gate (pace/AH_stage2_auto.sh)
    j7=$(AH_CMD=stage2-auto sbatch "${S[@]}" --dependency=afterany:$j4:$j5:$j6:$j6b:$j6c --export=ALL pace/AH_cpu.sbatch)
    log "$(date -Iseconds) stage32: none-vu $j1 none-vs $j2 stage3 $j3 off-q0 $j4 off-q1 $j5 off-l $j6 off-g $j6b off-m $j6c stage2-gate $j7"
    ;;
  stage4)
    a=${2:?first index}; b=${3:?last index}; k=0
    nm=$(python3 -c "import json;print(len(json.load(open('$R/gates/stage2.json'))['two_models']['carried']))")
    if (( nm == 2 )) && (( a % 2 == 0 || b % 2 == 1 )) && (( b <= 20 )); then
      echo "with two carrying models a wave must be whole pairs: A odd, B even (D-AH6)" >&2; exit 2
    fi
    while IFS='|' read -r tier name t args; do
      k=$((k + 1))
      (( k < a || k > b )) && continue
      [[ "$t" == 0 ]] && continue  # a placeholder keeping the two models' lists aligned
      j=$(AH_COMMIT="$(git rev-parse HEAD)" AH_CMD=loop AH_ARGS="$args --calib $R/gates/stage2.json --require smoke,stage3,stage2" sbatch "${S[@]}" --time="$t" --job-name="AH-$name" --export=ALL pace/AH_job.sbatch)
      log "$(date -Iseconds) stage4 $k $tier $name $j"
    done < <(stage4_list || exit 1)
    ;;
  list) stage4_list | nl ;;
  *) echo "usage: $0 stage32 | stage4 A B | list" >&2; exit 2 ;;
esac
