#!/usr/bin/env bash
# ES-v2 submission, from the ICE login node in the frozen checkout /storage/ice1/2/1/gmat3/research/ESv2/code, by the
# coordinator only, after the owner's approval and the ledger reservation (never by a design agent).
#   pace/research/ESv2_submit.sh smoke                   # prep (CPU) -> pilot at 40,000 (GPU, 1:05)  = the timing and
#                                                        #   competence smoke; reserve 1.08 GPU-h
#   pace/research/ESv2_submit.sh pilot-retry 40000|80000 # the ONE continuation of a pilot step (infrastructure failure,
#                                                        #   failed prep, or a time-guard stop), only while no pilot
#                                                        #   decision exists at that size; finished runs are skipped
#   pace/research/ESv2_submit.sh pilot80                 # only if the 40,000 pilot failed its rule: pilot at 80,000
#                                                        #   (GPU, 1:40); reserve 1.67 GPU-h
#   ESV2_PLAN=<detection|minimal|full> ESV2_SHARDS=<1-8> pace/research/ESv2_submit.sh main   (the owner chooses)
#                                                        # prep (CPU) -> SHARDS main jobs (GPU, afterok) -> Gate E (CPU,
#                                                        #   afterany) -> goal-line scoring (GPU, afterok) -> analysis
#                                                        #   (CPU, afterany); job limits from the pilot's measured rate
#                                                        #   (scripts/research/ESv2_cost.py --limits); prints the GPU-h
#                                                        #   to reserve
#   pace/research/ESv2_submit.sh continue                # the ONE continuation, for infrastructure failures or the time
#                                                        #   guard: missing main runs, Gate E (final), scoring, analysis
#   pace/research/ESv2_submit.sh status                  # prints the gates; submits nothing
# Refuses unless HEAD is exactly a research-ESv2-design-frozen-* tag and the checkout is clean. Every job carries
# -A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00. One submission log, $R/jobs.txt (a line per successful
# sbatch); a stage already in the log is refused (no duplicate submissions); a partial chain is cancelled.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESv2
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd "$R/code"
TAG=$(git tag --points-at HEAD | grep '^research-ESv2-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not exactly at a research-ESv2-design-frozen-* tag: nothing submitted"; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty checkout: nothing submitted"; exit 1; }
mkdir -p "$R/logs" "$R/gates"
LOG=$R/jobs.txt
COMMON=(-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00 --kill-on-invalid-dep=yes)
STAGE=${1:?smoke, pilot80, main, continue or status}

gate() { "$PY" -c "import json,sys; d=json.load(open('$R/gates/$1.json')); print(d.get('$2'))" 2>/dev/null || echo none; }
logged() { [[ -f "$LOG" ]] && grep -q " stage=$1 " "$LOG"; }
sub() {   # stage name, then sbatch arguments; prints the job id; logs only a successful submission
  local st=$1; shift
  local id
  id=$(env -u ESV2_DEV -u PYTHONPATH sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "$id" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $TAG $(git rev-parse --short HEAD) stage=$st job=$id sbatch ${COMMON[*]} $*" >> "$LOG"
  echo "$id"
}
active() {   # ES-v2 job ids from the log that are still queued or running
  local ids q
  ids=$(grep -oE 'job=[0-9]+' "$LOG" 2>/dev/null | cut -d= -f2 | sort -u || true)
  q=$(squeue -h -u "$USER" -o %i | sort -u) || { echo "squeue failed"; exit 1; }
  comm -12 <(echo "$ids") <(echo "$q") | tr '\n' ' '
}
cancel_all() { [[ $# -gt 0 ]] && scancel "$@"; echo "partial chain cancelled: $*"; }

limits() {   # plan size shards -> sets MLIM SLIM RES from the pilot's measured rate
  read -r MLIM SLIM RES < <("$PY" scripts/research/ESv2_cost.py --timing "$R/gates/timing_pilot_n$2.json" --limits "$1" "$2" "$3")
  [[ -n "${MLIM:-}" && -n "${SLIM:-}" ]] || { echo "the cost helper gave no job limits (pilot timing file?): nothing submitted"; exit 1; }
  # walltime and deadline sanity (pipeline review finding 11): no shard above 16 h, and the whole chain (main limit,
  # Gate E 0:20, scoring limit, analysis 0:30, plus an hour of queueing) must end before the --deadline
  local ms ss
  ms=$(echo "$MLIM" | awk -F: '{print $1*3600+$2*60+$3}'); ss=$(echo "$SLIM" | awk -F: '{print $1*3600+$2*60+$3}')
  (( ms <= 16 * 3600 )) || { echo "a main shard would need $MLIM: use more shards (ESV2_SHARDS); nothing submitted"; exit 1; }
  (( $(date +%s) + ms + 1200 + ss + 1800 + 3600 <= $(date -d 2026-12-16T21:00:00 +%s) )) \
    || { echo "the chain cannot finish before the deadline 2026-12-16 21:00 with $MLIM per shard: nothing submitted"; exit 1; }
}

main_chain() {   # plan size shards prefix(""|"cont-") with_prep(0|1)
  local plan=$1 size=$2 shards=$3 pre=$4 prep=$5 p="" ids=() mains=() dep k m e s z final=0
  [[ -n "$pre" ]] && final=1
  limits "$plan" "$size" "$shards"
  echo "plan $plan, $size episodes, $shards shards: main limit $MLIM each, scoring limit $SLIM; reserve $RES GPU-h"
  if [[ $prep == 1 ]]; then
    p=$(STAGE=main VERSION=$plan sub "${pre}prep-main" -p ice-cpu -o "$R/logs/prep_main_%j.out" \
        pace/research/ESv2_prep.sbatch) || { echo "prep submission failed; nothing submitted"; exit 1; }
    ids+=("$p")
  fi
  for ((k = 0; k < shards; k++)); do
    dep=(); [[ -n "$p" ]] && dep=(--dependency=afterok:$p)
    m=$(VERSION=$plan SHARD=$k SHARDS=$shards sub "${pre}main-$k" -p ice-gpu -t "$MLIM" ${dep[@]+"${dep[@]}"} \
        -o "$R/logs/main_${k}of${shards}_%j.out" pace/research/ESv2_main.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
    ids+=("$m"); mains+=("$m")
  done
  e=$(FINAL=$final sub "${pre}gateE" -p ice-cpu --dependency=afterany:$(IFS=:; echo "${mains[*]}") \
      -o "$R/logs/gateE_%j.out" pace/research/ESv2_gateE.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
  ids+=("$e")
  s=$(sub "${pre}score" -p ice-gpu -t "$SLIM" --dependency=afterok:$e -o "$R/logs/score_%j.out" \
      pace/research/ESv2_score.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
  ids+=("$s")
  z=$(sub "${pre}analysis" -p ice-cpu --dependency=afterany:$s -o "$R/logs/analysis_%j.out" \
      pace/research/ESv2_analysis.sbatch) || { cancel_all "${ids[@]}"; exit 1; }
  echo "submitted: ${ids[*]} $z"
}

case "$STAGE" in
  status)
    for g in data_pilot pilot_n40000 pilot_n80000 pilot timing_pilot_n40000 data_main gate_E_status gate_E; do
      [[ -f "$R/gates/$g.json" ]] && echo "$g: $(head -c 600 "$R/gates/$g.json" | tr '\n' ' ')"
    done
    [[ -f "$LOG" ]] && cat "$LOG"; echo "active: $(active)" ;;
  smoke)
    logged smoke-prep && { echo "the smoke was already submitted (see $LOG)"; exit 1; }
    p=$(STAGE=pilot sub smoke-prep -p ice-cpu -o "$R/logs/prep_pilot_%j.out" pace/research/ESv2_prep.sbatch) \
      || { echo "prep submission failed; nothing submitted"; exit 1; }
    g=$(SIZE=40000 sub smoke-pilot40 -p ice-gpu -t 1:05:00 --dependency=afterok:$p \
        -o "$R/logs/pilot40_%j.out" pace/research/ESv2_pilot.sbatch) || { cancel_all "$p"; exit 1; }
    echo "smoke: prep $p, pilot (40,000 episodes, 4 null seeds, neutral line) $g; reserve 1.08 GPU-h" ;;
  pilot-retry)
    SIZE=${2:?40000 or 80000}
    case "$SIZE" in 40000) LIM=1:05:00 ;; 80000) LIM=1:40:00 ;; *) echo "size 40000 or 80000"; exit 1 ;; esac
    logged "pilot-retry-$SIZE" && { echo "the one pilot continuation at $SIZE was already used"; exit 1; }
    if [[ $SIZE == 40000 ]]; then logged smoke-prep || { echo "no smoke to continue"; exit 1; }
    else logged pilot80 || { echo "no 80,000 pilot to continue"; exit 1; }; fi
    a=$(active); [[ -z "${a// /}" ]] || { echo "ES-v2 jobs still active: $a"; exit 1; }
    st=$(gate pilot_n$SIZE state); ps=$(gate pilot_n$SIZE pass)
    [[ "$ps" == none || "$st" == incomplete ]] || { echo "pilot_n$SIZE has a verdict ($ps): no continuation"; exit 1; }
    echo "PILOT CONTINUATION at $SIZE (infrastructure or time guard only; record the reason in ESv2_pipeline.md)"
    dep=()
    if [[ "$(gate data_pilot pass)" != True ]]; then
      p=$(STAGE=pilot sub "pilot-retry-$SIZE-prep" -p ice-cpu -o "$R/logs/prep_pilot_%j.out" pace/research/ESv2_prep.sbatch) \
        || { echo "prep submission failed"; exit 1; }
      dep=(--dependency=afterok:$p)
    fi
    g=$(SIZE=$SIZE sub "pilot-retry-$SIZE" -p ice-gpu -t "$LIM" ${dep[@]+"${dep[@]}"} -o "$R/logs/pilot${SIZE}_%j.out" \
        pace/research/ESv2_pilot.sbatch) || { [[ ${#dep[@]} -gt 0 ]] && cancel_all "$p"; exit 1; }
    echo "pilot continuation: $g (limit $LIM)" ;;
  pilot80)
    logged pilot80 && { echo "the 80,000 pilot was already submitted"; exit 1; }
    [[ "$(gate pilot state)" == "awaiting 80000" ]] || { echo "pilot80 only after the 40,000 pilot failed its rule"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "ES-v2 jobs still active: $a"; exit 1; }
    g=$(SIZE=80000 sub pilot80 -p ice-gpu -t 1:40:00 -o "$R/logs/pilot80_%j.out" pace/research/ESv2_pilot.sbatch) \
      || { echo "submission failed"; exit 1; }
    echo "pilot at 80,000 episodes: $g; reserve 1.67 GPU-h" ;;
  main)
    logged prep-main && { echo "the main chain was already submitted (the continuation is 'continue')"; exit 1; }
    [[ "$(gate pilot pass)" == "True" ]] || { echo "no passing pilot decision: main refused"; exit 1; }
    PLAN=${ESV2_PLAN:?set ESV2_PLAN=detection, minimal or full}
    case "$PLAN" in detection|minimal|full) ;; *) echo "bad plan"; exit 1 ;; esac
    SHARDS=${ESV2_SHARDS:-1}
    [[ "$SHARDS" =~ ^[1-8]$ ]] || { echo "ESV2_SHARDS must be 1 to 8"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "ES-v2 jobs still active: $a"; exit 1; }
    main_chain "$PLAN" "$(gate pilot size)" "$SHARDS" "" 1 ;;
  continue)
    logged prep-main || { echo "no main chain to continue"; exit 1; }
    grep -q " stage=cont-" "$LOG" && { echo "the one continuation was already used"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "ES-v2 jobs still active: $a"; exit 1; }
    [[ "$(gate data_main pass)" == "True" ]] || { echo "the main data gate did not pass: nothing to continue"; exit 1; }
    PLAN=$(gate data_main version); SIZE=$(gate data_main size); SHARDS=${ESV2_SHARDS:-1}
    echo "CONTINUATION (design section 8: one, for infrastructure failures or the time guard; record the reason in ESv2_runs.md)"
    if [[ "$(gate gate_E state)" == computed ]]; then
      limits "$PLAN" "$SIZE" "$SHARDS"
      s=$(sub cont-score -p ice-gpu -t "$SLIM" -o "$R/logs/score_%j.out" pace/research/ESv2_score.sbatch) || exit 1
      z=$(sub cont-analysis -p ice-cpu --dependency=afterany:$s -o "$R/logs/analysis_%j.out" \
          pace/research/ESv2_analysis.sbatch) || { cancel_all "$s"; exit 1; }
      echo "continuation: scoring $s, analysis $z; reserve the scoring limit $SLIM"
    else
      main_chain "$PLAN" "$SIZE" "$SHARDS" cont- 0
    fi ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
