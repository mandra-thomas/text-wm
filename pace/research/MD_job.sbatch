#!/bin/bash
#SBATCH --job-name=PAS-MD
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/MD/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/MD/logs/%x_%j.err
# One group of models in sequence on one GPU (pattern of BG_job.sbatch); submitted by MD_submit.sh only, which sets
# MD_CODE_HINT, MD_STAGE (main | smoke | analyse), MD_MODELS, MD_LIMIT_S, MD_MIN_MIB and MD_FINAL.
# Per model: smoke items -> start gate -> calibration and practice (no goal cue) -> practice gate -> evaluation. Each arrow is a
# rule fixed in the code, written to gates/ before the next step. A model stopped by a gate stays
# stopped. Everything resumes per item; markers are atomic; clean stop before the limit (exit 3).
source "${MD_CODE_HINT:?set by MD_submit.sh}/pace/research/MD_env.sh"
START=$(date +%s)
STOP=$(( START + ${MD_LIMIT_S:?} - 300 ))
read -r -a MODELS <<< "${MD_MODELS:?}"
csv() { local IFS=,; echo "${MODELS[*]}"; }
echo "=== MD ${MD_STAGE} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${MD_TAG} models=${MODELS[*]}"
"${PY}" -m wf.research.md.frozen --check "${MD_ROOT}/items"
if [[ "${MD_STAGE}" == analyse ]]; then
  "${PY}" -m wf.research.md.analysis --root "${MD_ROOT}" --models "$(csv)" ${MD_FINAL:+--final}
  exit $?
fi
# the card, before any weights are loaded; score.py also refuses a card of another type than the model's earlier scores
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
MIB="${MIB// /}"
echo "card: ${CARD}, ${MIB} MiB (need ${MD_MIN_MIB:?})"
[[ "${CARD}" =~ (L40S|A100|H100|H200) && "${MIB}" -ge "${MD_MIN_MIB}" ]] || { echo "wrong card: stopped before loading weights"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT
weights() {  # <model>: the shared cache, or a manifest-checked node-local download (LS's route, unchanged)
  cleanup
  export HF_HUB_CACHE="${MD_HF}"
  if [[ "$("${PY}" -c 'import sys; from wf.research.ls.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1")" == local ]]; then
    LOCAL="${TMPDIR:-/tmp}/md_hf_${SLURM_JOB_ID:-x}_$1"
    mkdir -p "${LOCAL}" || return 1
    echo "=== weights: downloading $1 to node-local disk $(date)"
    HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.ls.weights --model "$1" --cache "${LOCAL}" \
      --out "${MD_ROOT}/weights/$1_${SLURM_JOB_ID:-x}.json" || return 1
    export HF_HUB_CACHE="${LOCAL}"
  fi
}
score() { "${PY}" -m wf.research.md.score --model "$1" --partition "$2" --root "${MD_ROOT}" --stop-epoch "${STOP}"; }
run_model() {  # <model>; returns 0 done, 3 clean stop, other failure
  local m="$1" ev r
  if "${PY}" -c 'import json,os,sys
r, m = sys.argv[1:]
ev, g, s = f"{r}/evaluation/{m}/DONE.json", f"{r}/gates/{m}.json", f"{r}/gates/start_{m}.json"
done = os.path.exists(ev) or (os.path.exists(g) and not json.load(open(g))["evaluate"]) or (os.path.exists(s) and json.load(open(s))["exit"] == 1)
sys.exit(0 if done else 1)' "${MD_ROOT}" "${m}"; then
    echo "=== ${m}: already finished or stopped by a gate; skipped"; return 0      # before any weights are downloaded
  fi
  weights "${m}" || return 1
  score "${m}" smoke || return $?
  r=0; "${PY}" -m wf.research.md.gate --start "${m}" --root "${MD_ROOT}" || r=$?
  (( r != 3 )) || return 3
  if (( r != 0 )); then echo "=== ${m}: start gate says stop"; return 0; fi
  [[ "${MD_STAGE}" == smoke ]] && return 0
  score "${m}" calibration,practice || return $?
  [[ -s "${MD_ROOT}/gates/${m}.json" ]] || "${PY}" -m wf.research.md.gate --practice "${m}" --root "${MD_ROOT}" || return $?
  ev=$("${PY}" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["evaluate"]))' "${MD_ROOT}/gates/${m}.json") || return 1
  if [[ "${ev}" != 1 ]]; then echo "=== ${m}: practice gate says out of reach or not assessable; nothing evaluated"; return 0; fi
  score "${m}" evaluation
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
echo "=== MD END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
