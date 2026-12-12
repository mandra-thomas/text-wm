# DR3 main job: the seed loop (notes/research/DR3_design.md, section 8). Sourced by DR3_main.sbatch, and by the CPU
# dry-run test with stubbed functions. Portable to bash 3.2 and 5 (no mapfile; empty arrays guarded for set -u).
# Needs: R SUB LR LRA NA PROBES EST END_EPOCH MAXS CKF CKS, arrays SEEDS ARMS_, and functions
#   RUN <dr3.run args>          one training/scoring invocation (exit 0 on success)
#   start_check <dir>           exit 0 competent, 10 not competent, anything else a crash
#   platform_gate <s1> <s2>     exit 0 pass, 10 platform competence failed, 2 incomplete
# Sets: reason, fails.
ASSIGNED=$R/runs/ASSIGNED; touch "$ASSIGNED"
fails=0; reason=complete; MEASURED=0; starts=0

one_run() {   # arm seed: one arm run with one in-place retry; times full runs for the estimate
  local ARM=$1 SEED=$2 OUTD=$R/runs/$SUB/$1/seed$2 T0 DUR FULL=1 ok=0 STAGE=D
  local CK=(--ckpt-fracs $CKF --ckpt-sets "$CKS") INIT=()
  [[ -f "$OUTD/DONE" ]] && return 0
  [[ -d "$OUTD/adapter_final" ]] && FULL=0
  [[ "$ARM" == r0_LR9 ]] && CK=(--ckpt-fracs)
  if [[ "$SUB" == B ]]; then INIT=(--init "$R/runs/A/seed$SEED/adapter_final_bf16"); STAGE=B; fi
  T0=$(date +%s)
  if RUN --stage $STAGE ${INIT[@]+"${INIT[@]}"} --arm "$ARM" --out "$OUTD" --seed "$SEED" --probes "$PROBES" --lr "$LR" "${CK[@]}"; then ok=1
  else echo "RETRY $ARM $SEED $(date)" | tee -a "$R/logs/retries.log"; FULL=0
    if RUN --stage $STAGE ${INIT[@]+"${INIT[@]}"} --arm "$ARM" --out "$OUTD" --seed "$SEED" --probes "$PROBES" --lr "$LR" "${CK[@]}"; then ok=1; fi
  fi
  if (( ok )); then
    DUR=$(( $(date +%s) - T0 ))
    if (( FULL )); then if (( MEASURED == 0 )); then EST=$DUR; MEASURED=1; elif (( DUR > EST )); then EST=$DUR; fi; fi
    return 0
  fi
  echo "FAILED $OUTD"; fails=$((fails+1)); return 1
}

for SEED in "${SEEDS[@]}"; do
  [[ "$reason" != complete ]] && break
  if [[ "$SUB" == B && -f "$R/runs/A/seed$SEED/NOT_ASSIGNED" ]]; then starts=$((starts+1)); continue; fi
  if grep -qx "$SEED" "$ASSIGNED"; then
    [[ "$SUB" == B ]] && starts=$((starts+1))           # an assigned seed's start counts against the start limit
  else
    NRUNS=${#ARMS_[@]}; [[ "$SUB" == B ]] && NRUNS=$(( NRUNS + 1 ))
    LEFT=$(( END_EPOCH - $(date +%s) ))
    if (( LEFT < NRUNS * EST * 115 / 100 + 120 )); then
      echo "time budget: ${LEFT}s left, seed $SEED needs about $(( NRUNS * EST ))s: stopping"; reason="time budget"; break
    fi
    if [[ "$SUB" == B ]]; then
      if (( starts >= MAXS )); then echo "at most $MAXS starts: stopping"; reason="start limit"; break; fi
      starts=$((starts+1))
      A=$R/runs/A/seed$SEED
      if [[ ! -f "$A/DONE" ]]; then
        if ! RUN --stage A --out "$A" --seed "$SEED" --probes "$PROBES" --lr "$LRA" --n-train "$NA" --epochs 1 --ckpt-fracs; then
          echo "RETRY start $SEED" | tee -a "$R/logs/retries.log"
          if ! RUN --stage A --out "$A" --seed "$SEED" --probes "$PROBES" --lr "$LRA" --n-train "$NA" --epochs 1 --ckpt-fracs; then
            echo "FAILED start $SEED"; fails=$((fails+1))
            if (( fails >= 3 )); then echo "three failed runs: stopping"; reason=failures; break; fi
            continue
          fi
        fi
      fi
      src=0; start_check "$A" || src=$?
      if [[ $src == 10 ]]; then
        echo "start $SEED not competent: not assigned"; touch "$A/NOT_ASSIGNED"; rm -rf "$A/adapter_final_bf16"; continue
      fi
      if [[ $src != 0 ]]; then echo "start check crashed ($src)"; reason="start check crashed"; break; fi
    fi
    echo "$SEED" >> "$ASSIGNED"
  fi
  echo "== seed $SEED $(date)"
  for ARM in "${ARMS_[@]}"; do one_run "$ARM" "$SEED" || true; done
  if (( fails >= 3 )); then echo "three failed runs: stopping"; reason=failures; break; fi
  POS=$(grep -nx "$SEED" "$ASSIGNED" | head -1 | cut -d: -f1)
  if (( POS >= 2 )) && [[ ! -f "$R/runs/gate_platform.json" ]]; then
    FIRST2=( $(head -2 "$ASSIGNED") )
    grc=0; platform_gate "${FIRST2[0]}" "${FIRST2[1]}" || grc=$?
    if [[ $grc == 10 ]]; then echo "platform gate failed: stopping"; reason="platform gate"; break; fi
    if [[ $grc != 0 ]]; then echo "platform gate incomplete or crashed ($grc)"; reason="platform gate incomplete"; break; fi
  fi
done
