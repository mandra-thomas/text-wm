#!/bin/bash
# QFL submission: pace/research/QFL_submit.sh {qual|dev|conf|all} <model> [--dry-run]
#   all  = qual chain (non-Qwen) then the development chain (afterany on the last qual link); the development job
#          submits the confirmatory shards itself once the model is admitted (QFL_AUTO_CONF=1).
#   conf = one chain per shard of the plan in qfl_conf/<model>/run_meta.json.
# Skip, never block: a model with a status marker, a finished stage or active jobs of the stage is skipped.
# Required env: QFL_BASE QFL_CODE QFL_SERVE_ENV QFL_HF_CACHE; optional QFL_TIME (default 16:00:00), QFL_LINKS (chain
# length, default 4), QFL_MEM (default 64G), QFL_G1_OUTCOME and QFL_B1_QUAL_DIR (Qwen3.5-9B).
set -euo pipefail
MODE="${1:?mode}"; MODEL="${2:?model}"; DRY="${3:-}"
BASE="${QFL_BASE:?}"; CODE="${QFL_CODE:?}"
TIME="${QFL_TIME:-16:00:00}"; LINKS="${QFL_LINKS:-4}"; MEM="${QFL_MEM:-64G}"
EXCL="atl1-1-03-004-21-0,atl1-1-03-004-23-0"
mkdir -p "${BASE}/logs"
TIME_S=$(awk -F: '{print ($1*3600)+($2*60)+$3}' <<< "${TIME}")
[[ -f "${BASE}/status/${MODEL}.json" ]] && { echo "${MODEL}: status marker present; skipped"; exit 0; }
CARD="${BASE}/card/${MODEL}/card_choice.json"
[[ -f "${CARD}" ]] || { echo "${MODEL}: ${CARD} missing (operator writes it first)"; exit 2; }
read -r PART CONS < <(python3 - "${CODE}/notes/research/paperA_cpu/designs/QFL_cards.json" "${CARD}" <<'PY'
import json, sys
cards, want = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))["device"]
t = [v for v in cards["types"].values() if v["device"] == want]
assert len(t) == 1, f"card_choice device {want!r} is not one QFL_cards.json type"
print(t[0]["partition"], t[0]["constraint"])
PY
)
active() {  # active job ids of this model and stage recorded in jobs.txt
  local ids; ids=$(awk -v m="${MODEL}" -v s="$1" '$2==m && $3==s {print $1}' "${BASE}/logs/jobs.txt" 2>/dev/null | paste -sd, -)
  [[ -n "${ids}" ]] && squeue -h -j "${ids}" -o %i 2>/dev/null | head -1
}
sub() {  # $1 stage, $2 shard ("-"), $3 dependency job ("" = none); prints the job id
  local dep=() prev=""
  [[ -n "$3" ]] && { dep=(--dependency="afterany:$3"); prev="$3"; }
  if [[ "${DRY}" == --dry-run ]]; then echo "DRY$RANDOM"; return; fi
  local id
  id=$(env -u WF_MOCK_SCORE -u QFL_MOCK_DEVICE QFL_MODEL="${MODEL}" QFL_STAGE="$1" QFL_SHARD="${2/-/}" \
       QFL_PREV_JOB="${prev}" QFL_CONF_TIME_S="${TIME_S}" \
       sbatch --parsable --export=ALL -p "${PART}" --constraint="${CONS}" --exclude="${EXCL}" --time="${TIME}" \
       --mem="${MEM}" --job-name="QFL-$1-${MODEL}" --output="${BASE}/logs/QFL_%j.out" --error="${BASE}/logs/QFL_%j.err" \
       "${dep[@]}" "${CODE}/pace/research/QFL_run.sbatch")
  echo "${id} ${MODEL} $1 ${2} prev=${prev:-none} $(date '+%F %T')" >> "${BASE}/logs/jobs.txt"
  echo "${id}"
}
chain() {  # $1 stage, $2 shard, $3 first dependency; LINKS jobs, each afterany on the previous
  local last="$3" i
  for (( i = 0; i < LINKS; i++ )); do last=$(sub "$1" "$2" "${last}"); done
  echo "${last}"
}
qual_chain() {
  [[ "${MODEL}" == qwen3.5-9b ]] && { echo ""; return; }
  [[ -f "${BASE}/calib/${MODEL}/qfl_thresholds_outcome.json" ]] && { echo ""; return; }
  [[ -n "$(active qual)" ]] && { echo "${MODEL}: qualification jobs active; skipped" >&2; echo ""; return; }
  chain qual - ""
}
dev_chain() {  # $1 dependency
  [[ -f "${BASE}/qfl_conf/${MODEL}/run_meta.json" ]] && { echo "${MODEL}: development stage done" >&2; return; }
  [[ -n "$(active dev)" ]] && { echo "${MODEL}: development jobs active; skipped" >&2; return; }
  chain dev - "$1" >/dev/null
}
case "${MODE}" in
  qual) qual_chain >/dev/null ;;
  dev)  dev_chain "" ;;
  all)  last=$(qual_chain); dev_chain "${last}" ;;
  conf)
    META="${BASE}/qfl_conf/${MODEL}/run_meta.json"
    [[ -f "${META}" ]] || { echo "${MODEL}: not admitted or development not finished"; exit 0; }
    S=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["shard_plan"]["n_shards"])' "${META}")
    PLAN_T=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["shard_plan"]["T_s"]))' "${META}")
    (( PLAN_T == TIME_S )) || { echo "${MODEL}: QFL_TIME ${TIME_S}s differs from the plan's T ${PLAN_T}s: refused"; exit 2; }
    [[ -n "$(active conf)" ]] && { echo "${MODEL}: confirmatory jobs active; skipped"; exit 0; }
    for (( k = 0; k < S; k++ )); do
      [[ -f "${BASE}/qfl_conf/${MODEL}/complete_shard${k}.json" ]] && continue
      chain conf "${k}" "" >/dev/null
    done ;;
  *) echo "unknown mode ${MODE}"; exit 2 ;;
esac
