#!/bin/bash
#SBATCH --job-name=FMT-outcome
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# Outcome-format scorer. Same resume rules as DSPA_score.sbatch, different readout.
# DSPA_DONE is written only after every task, and the optional gate, have exited 0.
#SBATCH --export=ALL
source "${DSPA_CODE_HINT:?}/pace/research/DSPA_env.sh"
START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${DSPA_LIMIT_S:-3600} ))}"
STOP=$(( END - ${DSPA_MARGIN:-240} ))
MODEL="${DSPA_MODEL:?}"
MIN_MIB="${DSPA_MIN_MIB:-40000}"

echo "=== OUTCOME START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=${DSPA_TAG} model=${MODEL}"
IFS=, read -r CARD MIB < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
echo "card: ${CARD}, ${MIB} MiB (need ${MIN_MIB})"
[[ "${CARD}" =~ (L40S|A100|H100|H200|A40) && "${MIB// /}" -ge "${MIN_MIB}" ]] || { echo "wrong card: refused"; exit 5; }
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'

LOCAL=""
cleanup() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup EXIT

WEIGHTS_MODE="$("${PY}" -c 'import sys; from wf.research.ds.models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "${MODEL}")"
if [[ "${WEIGHTS_MODE}" == "local" ]]; then
  LOCAL="${TMPDIR:-/tmp}/dspa_hf_${SLURM_JOB_ID:-x}_${MODEL}"
  mkdir -p "${LOCAL}"
  echo "=== weights: downloading ${MODEL} to ${LOCAL} $(date)"
  HF_HUB_OFFLINE=0 HF_XET_CACHE="${LOCAL}/xet" "${PY}" -m wf.research.natcons.weights \
    --model "${MODEL}" --cache "${LOCAL}" --out "${DSPA_BASE}/weights/${MODEL}_${SLURM_JOB_ID:-x}.json"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}" HF_HUB_OFFLINE=1
fi

overall_rc=0
IFS=';' read -r -a TASKS <<< "${DSPA_TASKS:?}"
for spec in "${TASKS[@]}"; do
  [[ -z "${spec}" ]] && continue
  IFS='|' read -r rname ipath part conds shard maxst <<< "${spec}"
  if [[ "${ipath}" != /* ]]; then ipath="${DSPA_CODE}/${ipath}"; fi
  [[ -f "${ipath}" ]] || { echo "ERROR missing items ${ipath}"; overall_rc=2; continue; }
  if [[ -f "${ipath}.sha256" ]]; then
    (cd "$(dirname "${ipath}")" && sha256sum -c --quiet "$(basename "${ipath}").sha256") || { echo "ERROR sha mismatch ${ipath}"; overall_rc=2; continue; }
  fi
  conds_csv="${conds//+/,}"
  out="${DSPA_BASE}/runs/${rname}/${MODEL}"
  mkdir -p "${out}"
  echo "=== TASK run=${rname} part=${part} conds=${conds_csv:-all} shard=${shard:-0/1} $(date)"
  set +e
  "${PY}" -m wf.research.ds_pa.score_outcome \
    --model "${MODEL}" \
    --items "${ipath}" \
    --out "${out}" \
    --partition "${part:-all}" \
    --conds "${conds_csv:-}" \
    --shard "${shard:-0/1}" \
    --max-states "${maxst:-0}" \
    --stop-epoch "${STOP}"
  rc=$?
  set -e
  echo "=== TASK ${rname} rc=${rc} $(date)"
  if (( rc == 3 )); then
    overall_rc=3
    break
  elif (( rc != 0 )); then
    overall_rc=${rc}
    break
  fi
done

if (( overall_rc == 0 && ${DSPA_GATE:-0} == 1 )); then
  gate_out="${DSPA_BASE}/runs/outcome_qual/${MODEL}/gate.json"
  echo "=== GATE $(date)"
  set +e
  "${PY}" -m wf.research.ds_pa.gate_outcome \
    --items "${DSPA_CODE}/data/ds_pa/depdag_v1.jsonl.gz" \
    --scores "${DSPA_BASE}/runs/outcome_qual/${MODEL}" \
    --model "${MODEL}" \
    --out "${gate_out}"
  grc=$?
  set -e
  echo "=== GATE rc=${grc} $(date)"
  if (( grc != 0 )); then overall_rc=${grc}; fi
fi

if (( overall_rc == 0 )); then
  [[ -n "${DSPA_DONE:-}" ]] || { echo "DSPA_DONE is unset"; exit 2; }
  mkdir -p "$(dirname "${DSPA_DONE}")"
  tmp="${DSPA_DONE}.tmp.$$"
  date "+%FT%T%z" > "${tmp}"
  mv -f "${tmp}" "${DSPA_DONE}"
fi

cleanup
echo "=== OUTCOME END $(date) rc=${overall_rc} elapsed $(( $(date +%s) - START ))s"
exit "${overall_rc}"
