#!/bin/bash
#SBATCH --job-name=TG-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
# TG main (GPU; notes/research/TG_design.md, section 10). Its -t is set by TG_submit.sh from the plan. Does nothing
# unless the prepare record (this commit, this plan) and the smoke gate passed. Seeds in config order; a seed starts
# only if its three runs fit (3 x estimate x 1.15 + 120 s); each run has one in-place retry; after the second seed the
# platform gate (at least 5 of the 6 new runs competent on the neutral line) decides whether training continues (a
# failure is scientific and never retried). Every run is kept and analysed; none is dropped for its contrast.
source pace/research/TG_env.sh
LOCAL=/tmp/tg_${SLURM_JOB_ID:-local}; STABLE=/tmp/tg_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
end_record() { "$PY" -c "import json,sys,time; json.dump({'reason': sys.argv[1], 'failed_runs': int(sys.argv[2]), 'job': sys.argv[3], 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}, open('$R/MAIN_END','w'), indent=1)" "$1" "$2" "${SLURM_JOB_ID:-}"; }
prep_ok || { echo "prepare record absent or stale: no work"; end_record "no work: prepare" 0; exit 0; }
passes "$R/smoke/gate_smoke.json" || { echo "smoke gate absent or not passing: no work"; end_record "no work: smoke gate" 0; exit 0; }
[[ -f "$R/runs/gate_platform.json" ]] && ! passes "$R/runs/gate_platform.json" && [[ "$(cat "$R/runs/gate_platform.json")" == *'"pass": false'* ]] && { echo "platform gate failed earlier: no work"; exit 0; }
mkdir -p "$R/runs/D" "$R/logs"
fetch_backbone
END=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
if [[ "$END" =~ ^20[0-9][0-9]- ]]; then END_EPOCH=$(date -d "$END" +%s); else END_EPOCH=$(( $(date +%s) + 3600 )); fi
CFG=$("$PY" -c "from wf.research.tg import config as K; print(K.EST_RUN_SEC, K.RECIPE['lr'], K.PLATFORM_GATE_SEEDS)") || { end_record "config read failed" 0; exit 3; }
read -r EST LR GATE_N <<< "$CFG"
SEEDLIST=$("$PY" -c "import json; print(*json.load(open('$R/refs/version.json'))['seeds'])") || { end_record "version read failed" 0; exit 3; }
read -r -a SEEDS <<< "$SEEDLIST"
ARMS_=(xp1 rp1_LR9 rp1w_LR9)
fails=0; reason=complete; MEASURED=0; done_seeds=0
one_run() {   # arm seed [outdir]; one in-place retry; times full runs for the estimate
  local ARM=$1 SEED=$2 OUTD=${3:-$R/runs/D/$1/seed$2} T0 DUR FULL=1 ok=0
  [[ -f "$OUTD/DONE" ]] && return 0
  [[ -d "$OUTD/adapter_final" ]] && FULL=0
  T0=$(date +%s)
  RUNARGS=(--stage D --arm "$ARM" --seed "$SEED" --out "$OUTD" --base "$STABLE" --base-id Qwen/Qwen3-1.7B-Base --probes "$PROBES" --lr "$LR" --ckpt-fracs)
  if "$PY" -m wf.research.tg.run "${RUNARGS[@]}" < /dev/null; then ok=1
  else echo "RETRY $ARM $SEED $(date)" | tee -a "$R/logs/retries.log"; FULL=0
    if "$PY" -m wf.research.tg.run "${RUNARGS[@]}" < /dev/null; then ok=1; fi
  fi
  if (( ok )); then
    DUR=$(( $(date +%s) - T0 ))
    if (( FULL )); then if (( MEASURED == 0 )); then EST=$DUR; MEASURED=1; elif (( DUR > EST )); then EST=$DUR; fi; fi
    return 0
  fi
  echo "FAILED $OUTD"; fails=$((fails+1)); return 1
}
for SEED in "${SEEDS[@]}"; do
  if ! [[ -f "$R/runs/D/xp1/seed$SEED/DONE" && -f "$R/runs/D/rp1_LR9/seed$SEED/DONE" && -f "$R/runs/D/rp1w_LR9/seed$SEED/DONE" ]]; then
    LEFT=$(( END_EPOCH - $(date +%s) ))
    NR=3; (( done_seeds == 0 )) && NR=4          # the first seed also runs the anchor
    if (( LEFT < NR * EST * 115 / 100 + 120 )); then echo "time budget: ${LEFT}s left: stopping before seed $SEED"; reason="time budget"; break; fi
  fi
  echo "== seed $SEED $(date)"
  for ARM in "${ARMS_[@]}"; do one_run "$ARM" "$SEED" || true; done
  # anchor (review T8): DR3's rp1 at the first seed, retrained through TG's runner on this platform, compared with
  # DR3's stored run by the analysis (descriptive; a difference above 0.16 nats in E qualifies the joint readings)
  if (( done_seeds == 0 )); then one_run rp1 "$SEED" "$R/runs/anchor/rp1/seed$SEED" || true; fi
  if (( fails >= 3 )); then echo "three failed runs: stopping"; reason=failures; break; fi
  done_seeds=$((done_seeds+1))
  if (( done_seeds == GATE_N )) && [[ ! -f "$R/runs/gate_platform.json" || "$(cat "$R/runs/gate_platform.json")" == *'"pass": null'* ]]; then
    grc=0; "$PY" scripts/research/TG_analysis.py platform-gate "$R/runs/D" "$PROBES" "$R/runs/gate_platform.json" --seeds "${SEEDS[@]:0:$GATE_N}" || grc=$?
    if [[ $grc == 10 ]]; then echo "platform gate failed: stopping"; reason="platform gate"; break; fi
    if [[ $grc != 0 ]]; then echo "platform gate incomplete ($grc): stopping"; reason="platform gate incomplete"; break; fi
  fi
done
end_record "$reason" "$fails"
( cd "$R/runs" && find . -name adapter_model.safetensors -print0 | sort -z | xargs -0 -r sha256sum > ADAPTERS.sha256 ) || true
echo "main end: $reason, failed runs $fails $(date)"; du -sh "$R/runs" || true
[[ "$reason" == failures || "$reason" == "platform gate incomplete" ]] && exit 5
exit 0
