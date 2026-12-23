#!/bin/bash
# QFL submission: pace/research/QFL_submit.sh {qual|dev|conf|all|switch} <model> [--dry-run]
#   all  = qual chain (non-Qwen) then the development chain (afterany on the last qual link); the development job
#          submits the confirmatory shards itself once the model is admitted (QFL_AUTO_CONF=1).
#   conf = one chain per shard of the plan in qfl_conf/<model>/run_meta.json.
# Skip, never block: a model with a status marker, a finished stage or active jobs of the stage is skipped.
#   conf with every shard complete but DONE.json, selfreplay.json or rescore.json missing: one finishing job (shard 0).
#   switch = the card switch rule (design §12, QFL_cards.json switch_rule): card/<model>/card_choice.json names the
#          preferred type before the model's first job. If that first job has not started within 48 h of queueing,
#          cancel it (scancel), then run `QFL_submit.sh switch <model>` BEFORE any other job of the model is queued. It
#          refuses if a job of the model is still queued or running, if any job of the model has started (job records,
#          qualification or development-smoke files, or a non-empty Slurm log of one of its jobs), if the first job was
#          queued less than 48 h ago, or if the switch was already made (card_choice.json.switched). Otherwise it
#          rewrites card_choice.json once to the alternative type and writes the marker. The type never changes after a
#          job of the model has started.
#   Qwen3.5-9B (dev, all): the committed B1 threshold file data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json (SHA-256
#          pinned below) is installed into calib/qwen3.5-9b/ with its .sha256 if absent; a file that differs is refused.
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
QWEN35_SHA=15ec5584cc7106ab29d3b840db7b8d541018bcc611a33285b9e52315e8697c88
install_qwen35_thresholds() {   # the committed B1 threshold file, never a regenerated or edited one
  local src="${CODE}/data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json"
  local dst="${BASE}/calib/qwen3.5-9b/qfl_thresholds_outcome.json"
  [[ "$(shasum -a 256 "${src}" | awk '{print $1}')" == "${QWEN35_SHA}" ]] \
    || { echo "committed Qwen3.5-9B threshold file: SHA-256 differs from ${QWEN35_SHA}; refused"; exit 2; }
  if [[ -f "${dst}" ]]; then
    cmp -s "${src}" "${dst}" || { echo "${dst} differs from the committed file: refused"; exit 2; }
  elif [[ "${DRY}" == --dry-run ]]; then
    echo "DRY: would install ${dst}"; return
  else
    mkdir -p "$(dirname "${dst}")"; cp "${src}" "${dst}"; echo "installed ${dst}"
  fi
  echo "${QWEN35_SHA}" > "${dst}.sha256"
}
if [[ "${MODE}" == switch ]]; then
  [[ -f "${CARD}.switched" ]] && { echo "${MODEL}: card already switched ($(cat "${CARD}.switched")): refused"; exit 2; }
  JOBIDS=$(awk -v m="${MODEL}" '$2==m {print $1}' "${BASE}/logs/jobs.txt" 2>/dev/null | paste -sd, -)
  [[ -n "${JOBIDS}" ]] || { echo "${MODEL}: no job recorded in logs/jobs.txt: refused"; exit 2; }
  [[ -z "$(squeue -h -j "${JOBIDS}" -o %i 2>/dev/null | head -1)" ]] \
    || { echo "${MODEL}: jobs still queued or running (cancel them first): refused"; exit 2; }
  for f in "${BASE}/qfl_dev/${MODEL}"/jobs/*.json "${BASE}/qfl_conf/${MODEL}"/jobs/*.json \
           "${BASE}/qfl_qual/${MODEL}"/* "${BASE}/qfl_devsmoke/${MODEL}"/*; do
    [[ -e "${f}" ]] && { echo "${MODEL}: a job has started (${f}): the card type is fixed; refused"; exit 2; }
  done
  for j in ${JOBIDS//,/ }; do
    [[ -s "${BASE}/logs/QFL_${j}.out" ]] && { echo "${MODEL}: job ${j} has started (log present): refused"; exit 2; }
  done
  FIRST=$(awk -v m="${MODEL}" '$2==m {print $(NF-1)" "$NF; exit}' "${BASE}/logs/jobs.txt")
  AGE=$(python3 -c 'import sys,time,datetime as d; print(int(time.time()-d.datetime.strptime(sys.argv[1],"%Y-%m-%d %H:%M:%S").timestamp()))' "${FIRST}")
  (( AGE >= 48 * 3600 )) || { echo "${MODEL}: first job queued ${AGE} s ago (< 48 h): refused"; exit 2; }
  python3 -c 'import json,sys
cards, card, model, dry = sys.argv[1:5]
c = json.load(open(cards)); cur = json.load(open(card)); m = c["models"][model]
pref, alt = c["types"][m["preferred"]]["device"], c["types"][m["alternative"]]["device"]
cd = cur["device"]
assert cd == pref, f"card_choice.json device {cd!r} is not the preferred {pref!r}"
print(f"{model}: card {pref!r} -> {alt!r}")
if dry != "--dry-run":
    json.dump({**cur, "device": alt}, open(card, "w"))' "${CODE}/notes/research/paperA_cpu/designs/QFL_cards.json" "${CARD}" "${MODEL}" "${DRY}"
  if [[ "${DRY}" != --dry-run ]]; then
    echo "$(date '+%F %T') switched to the alternative (48 h rule)" > "${CARD}.switched"
    echo "$(date "+%F %T") ${MODEL} card switched to the alternative" >> "${BASE}/logs/card_switch.txt"
  fi
  exit 0
fi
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
if [[ "${MODEL}" == qwen3.5-9b && ( "${MODE}" == dev || "${MODE}" == all ) ]]; then install_qwen35_thresholds; fi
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
    D="${BASE}/qfl_conf/${MODEL}"; n_open=0
    for (( k = 0; k < S; k++ )); do
      [[ -f "${D}/complete_shard${k}.json" ]] && continue
      n_open=$((n_open + 1))
      chain conf "${k}" "" >/dev/null
    done
    if (( n_open == 0 )) && ! [[ -f "${D}/DONE.json" && -f "${D}/selfreplay.json" && -f "${D}/rescore.json" ]]; then
      echo "${MODEL}: every shard complete, finishing records missing: one finishing job"
      sub conf 0 "" >/dev/null
    fi ;;
  *) echo "unknown mode ${MODE}"; exit 2 ;;
esac
