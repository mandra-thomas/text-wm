#!/bin/bash
#SBATCH --job-name=PAS-BG
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/BG/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/BG/logs/%x_%j.err
# One group of models in sequence on one GPU; submitted by BG_submit.sh only, which sets BG_CODE_HINT, BG_STAGE
# (smoke | main | analyse), BG_MODELS (space-separated), BG_LIMIT_S and BG_FINAL.
# Order per model in a main job: smoke items (skipped if the separate smoke did them) -> start gate -> calibration and
# practice items (no goal cue) -> gate file -> evaluation. Each arrow is a rule fixed in the code and written to
# runs/gates/ before the next step; a model that fails one is stopped there and the next model starts. Every stage resumes from per-item appends; DONE.json and gate files are written atomically. The job
# stops cleanly before its limit (exit 3); BG_submit.sh resume continues it.
source "${BG_CODE_HINT:?set by BG_submit.sh}/pace/research/BG_env.sh"
START=$(date +%s)
STOP=$(( START + ${BG_LIMIT_S:?} - 300 ))
read -r -a MODELS <<< "${BG_MODELS:?}"
csv() { local IFS=,; echo "${MODELS[*]}"; }
echo "=== BG ${BG_STAGE} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${BG_TAG} models=${MODELS[*]}"
"${PY}" -m wf.research.bg.frozen --check "${BG_ROOT}/items"
if [[ "${BG_STAGE}" == analyse ]]; then
  "${PY}" -m wf.research.bg.analysis --root "${BG_ROOT}" --models "$(csv)" ${BG_FINAL:+--final}
  exit $?
fi
# the card, before any weights are loaded: BG_MIN_MIB is set by the group (27-31B models need an 80 GB card)
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
echo "card: ${CARD}, ${MIB} MiB (need ${BG_MIN_MIB:?})"
[[ "${CARD}" =~ (L40S|A100|H100|H200) && "${MIB// /}" -ge "${BG_MIN_MIB}" ]] || { echo "wrong card: stopped before loading weights"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model>: the shared cache, or a manifest-checked node-local download (LS's route, unchanged)
  cleanup
  export HF_HUB_CACHE="${BG_HF}"
  if [[ "$("${PY}" -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")" == local ]]; then
    LOCAL="${TMPDIR:-/tmp}/bg_hf_${SLURM_JOB_ID:-x}_$1"
    mkdir -p "${LOCAL}" || return 1
    echo "=== weights: downloading $1 to node-local disk $(date)"
    HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.ls.weights --model "$1" --cache "${LOCAL}" \
      --out "${BG_ROOT}/weights/$1_${SLURM_JOB_ID:-x}.json" || return 1
    export HF_HUB_CACHE="${LOCAL}"
  fi
}
run_model() {  # <model>; returns 0 done, 3 clean stop, other failure
  local m="$1" ev
  if [[ "${BG_STAGE}" == main ]] && "${PY}" -c 'import json,os,sys
r, m = sys.argv[1:]
ev, g, s = f"{r}/evaluation/{m}/DONE.json", f"{r}/gates/{m}.json", f"{r}/gates/start_{m}.json"
done = os.path.exists(ev) or (os.path.exists(g) and not json.load(open(g))["evaluate"]) or (os.path.exists(s) and not json.load(open(s))["continue"])
sys.exit(0 if done else 1)' "${BG_ROOT}" "${m}"; then
    echo "=== ${m}: already finished or stopped by a gate; skipped"; return 0      # before any weights are downloaded
  fi
  weights "${m}" || return 1
  local extra=()
  case "${m}" in   # 7-8B bodies in float32 fit a 48 GB card; Qwen3.5-9B shares an 80 GB card with the 31B model
    gemma4-31b-it|qwen3.8-27b) ;;
    *) extra=(--fp32-check) ;;
  esac
  "${PY}" -m wf.research.bg.score --model "${m}" --partition smoke --root "${BG_ROOT}" --stop-epoch "${STOP}" ${extra[@]+"${extra[@]}"} || return $?
  [[ "${BG_STAGE}" == smoke ]] && return 0
  "${PY}" -m wf.research.bg.smoke --root "${BG_ROOT}" --start "${m}" || {
    ev=$?; echo "=== ${m}: start gate exit ${ev} (1: stopped for good, 3: slow node, resume)"; [[ "${ev}" == 3 ]] && return 3; return 4; }
  "${PY}" -m wf.research.bg.score --model "${m}" --partition calibration,practice --root "${BG_ROOT}" --stop-epoch "${STOP}" || return $?
  [[ -s "${BG_ROOT}/gates/${m}.json" ]] || "${PY}" -m wf.research.bg.calib --model "${m}" --root "${BG_ROOT}" || return $?
  ev=$("${PY}" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["evaluate"]))' "${BG_ROOT}/gates/${m}.json") || return 1
  if [[ "${ev}" != 1 ]]; then echo "=== ${m}: readout gate failed; nothing evaluated"; return 0; fi
  "${PY}" -m wf.research.bg.score --model "${m}" --partition evaluation --root "${BG_ROOT}" --stop-epoch "${STOP}"
}
rc=0
for m in "${MODELS[@]}"; do
  if (( $(date +%s) > STOP )); then echo "=== clean stop before ${m}"; rc=3; break; fi
  r=0
  run_model "${m}" || r=$?
  echo "=== ${m} exit ${r} $(date)"
  (( r == 0 )) || rc=${r}
done
cleanup
if [[ "${BG_STAGE}" == smoke ]]; then "${PY}" -m wf.research.bg.smoke --root "${BG_ROOT}" --models "$(csv)" || rc=$?; fi
echo "=== BG END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
