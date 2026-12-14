#!/usr/bin/env bash
# TG submission from the ICE login node in the frozen checkout ($R/code at a research-TG-design-frozen-* tag), by the
# coordinator after the owner's approval and a ledger reservation:
#   TG_PLAN=minimal pace/research/TG_submit.sh prep      # CPU: tests, references, reused-run record (alone)
#   TG_PLAN=minimal pace/research/TG_submit.sh smoke     # optional: the contrast-blind smoke alone (GPU 0:20), to inspect
#                                                        #   smoke/gate_smoke.json before committing the main budget
#   TG_PLAN=minimal pace/research/TG_submit.sh chain     # [smoke (GPU 0:20) unless its gate already passed] -> main (GPU)
#                                                        #   -> analysis (CPU, afterany on main and scratch); scratch (CPU)
#   TG_PLAN=minimal pace/research/TG_submit.sh resubmit  # the ONE resubmission of main + scratch + analysis (same plan), after all TG jobs ended
# Reserve in the ledger first (design section 9; the jobs' time limits): minimal 0.34 + 2.34 = 2.68 GPU-h; full
# 0.34 + 4.25 = 4.59 GPU-h. Expected use (DR3's measured 219 s a run, plus one anchor run): minimal about 1.8, full
# about 3.3 GPU-h. Main and smoke run on H200 only, as DR3's main job did.
# Every job: -A coc -q coc-ice --nice=$TG_NICE (default 0) --deadline=2026-12-16T21:00:00.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/TG
cd "$R/code"
TAG=$(git tag --points-at HEAD | grep -E '^research-TG-(design-frozen|deviation)-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "not at a TG tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
PLAN="${TG_PLAN:?set TG_PLAN=minimal or full}"
case "$PLAN" in minimal) T_MAIN=2:20:00 ;; full) T_MAIN=4:15:00 ;; *) echo "bad plan"; exit 1 ;; esac
NICE="${TG_NICE:-0}"
mkdir -p "$R/logs"
COMMON=(-A coc -q coc-ice "--nice=$NICE" --deadline=2026-12-16T21:00:00)
sub() {   # prints the job id; logs only a successful submission
  local id
  id=$(env -u TG_DEV -u PYTHONPATH TG_PLAN="$PLAN" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1   # TG_PLAN as a variable, not in --export (commas)
  [[ "$id" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $TAG $(git rev-parse --short HEAD) plan=$PLAN $id sbatch ${COMMON[*]} $*" >> "$R/jobs.txt"
  echo "$id"
}
prep_passed() { python3 -c "
import json,sys; p=json.load(open('$R/refs/prep_ok.json')); v=json.load(open('$R/refs/version.json'))
sys.exit(0 if p['commit']=='$(git rev-parse HEAD)' and v['plan']=='$PLAN' else 1)" 2>/dev/null; }
n_of() { if [[ -f "$R/jobs.txt" ]]; then grep -c "$1" "$R/jobs.txt" || true; else echo 0; fi; }
active() {
  local ids q
  ids=$( { grep -oE 'plan=[a-z]+ [0-9]+ ' "$R/jobs.txt" 2>/dev/null || true; } | awk '{print $2}' | sort -u)
  q=$( { squeue -h -u "$USER" -o %i 2>/dev/null || true; } | sort -u)
  comm -12 <(echo "$ids") <(echo "$q") | tr '\n' ' '
}
case "${1:?}" in
  prep)  [[ -z "$(active | tr -d ' ')" ]] || { echo "TG jobs still active"; exit 1; }
         [[ "$(n_of TG_main.sbatch)" == 0 ]] || { echo "a main job was already submitted: the prepare record (plan) is fixed"; exit 1; }
         i=$(sub -p ice-cpu -o "$R/logs/prep_%j.out" pace/research/TG_prep.sbatch) || { echo "submission failed"; exit 1; }; echo "$i" ;;
  smoke) prep_passed || { echo "prepare record absent, stale or for another plan"; exit 1; }
         [[ "$(n_of TG_smoke.sbatch)" == 0 ]] || { echo "smoke already submitted"; exit 1; }
         s=$(sub -p ice-gpu -t 0:20:00 -o "$R/logs/smoke_%j.out" pace/research/TG_smoke.sbatch) || { echo "submission failed"; exit 1; }; echo "smoke $s" ;;
  chain) prep_passed || { echo "prepare record absent, stale or for another plan"; exit 1; }
         [[ "$(n_of TG_main.sbatch)" == 0 ]] || { echo "already submitted"; exit 1; }
         a=$(active); [[ -z "${a// /}" ]] || { echo "TG jobs still active: $a"; exit 1; }
         if python3 -c "import json,sys; sys.exit(0 if json.load(open('$R/smoke/gate_smoke.json')).get('pass') is True else 1)" 2>/dev/null; then
           s=none; DEP=()
         else
           [[ "$(n_of TG_smoke.sbatch)" == 0 ]] || { echo "a smoke ran and its gate did not pass: stop and report"; exit 1; }
           s=$(sub -p ice-gpu -t 0:20:00 -o "$R/logs/smoke_%j.out" pace/research/TG_smoke.sbatch) || { echo "smoke submission failed; nothing submitted"; exit 1; }
           DEP=(--dependency=afterok:"$s")
         fi
         m=$(sub -p ice-gpu -t "$T_MAIN" ${DEP[@]+"${DEP[@]}"} -o "$R/logs/main_%j.out" pace/research/TG_main.sbatch) || { [[ $s != none ]] && scancel "$s"; echo "main submission failed; smoke $s cancelled"; exit 1; }
         c=$(sub -p ice-cpu -o "$R/logs/scratch_%j.out" pace/research/TG_scratch.sbatch) || { scancel $([[ $s != none ]] && echo "$s") "$m"; echo "scratch submission failed; $s $m cancelled"; exit 1; }
         z=$(sub -p ice-cpu --dependency=afterany:"$m":"$c" -o "$R/logs/analysis_%j.out" pace/research/TG_analysis.sbatch) || { scancel $([[ $s != none ]] && echo "$s") "$m" "$c"; echo "analysis submission failed; $s $m $c cancelled"; exit 1; }
         echo "smoke $s main $m scratch $c analysis $z" ;;
  resubmit) [[ "$(n_of TG_main.sbatch)" == 1 ]] || { echo "the one resubmission is allowed only after exactly one chain"; exit 1; }
         grep "TG_main.sbatch" "$R/jobs.txt" | grep -q "plan=$PLAN " || { echo "the resubmission must use the plan of the first chain"; exit 1; }
         a=$(active); [[ -z "${a// /}" ]] || { echo "earlier TG jobs still active: $a"; exit 1; }
         echo "RESUBMISSION (log the reason in TG_runs.md)"
         m=$(sub -p ice-gpu -t "$T_MAIN" -o "$R/logs/main_%j.out" pace/research/TG_main.sbatch) || { echo "failed"; exit 1; }
         c=$(sub -p ice-cpu -o "$R/logs/scratch_%j.out" pace/research/TG_scratch.sbatch) || { scancel "$m"; echo "failed; $m cancelled"; exit 1; }
         z=$(sub -p ice-cpu --dependency=afterany:"$m":"$c" -o "$R/logs/analysis_%j.out" pace/research/TG_analysis.sbatch) || { scancel "$m" "$c"; exit 1; }
         echo "main $m scratch $c analysis $z (finished runs are skipped)" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
