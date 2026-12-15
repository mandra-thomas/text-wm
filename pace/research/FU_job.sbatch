#!/bin/bash
#SBATCH --job-name=FU
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/FU/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/FU/logs/%x_%j.err
# One follow-up study per job; its models in sequence on one GPU (few jobs). Set by FU_submit.sh only:
#   FU_STUDY sbmech|lsmech|nreg; FU_STAGE smoke|main|analyse (analyse: no scoring, the analysis only, for a main
#   job that ended with a model's engineering failure after the other models finished); FU_MODELS (space-separated); FU_LIMIT_S (the -t limit, seconds).
# Every stage is resumable (per-unit appends with fsync, atomic DONE.json and gate files); a resubmission of the same
# stage continues where it stopped. Order inside a main job, per model: items checked -> practice (neutral line) ->
# gate written atomically -> evaluation only if the gate passed; the analysis runs once, after every model has a
# DONE.json or a failed gate, and writes metrics.json, report.md and SHA256SUMS. A smoke job scores contrast-free
# units only (practice items, neutral line; for nreg the blind and belief units of a seeded 12 states) and writes a
# contrast-blind readout (completeness, finiteness, answer mass, seconds per unit).
# sbatch runs a spooled copy of this file, so the execution checkout comes from the submit helper (FU_CODE_HINT);
# FU_env.sh then derives the code directory from its own location and checks it is FU/exec/<tag>.
source "${FU_CODE_HINT:?set by FU_submit.sh}/pace/research/FU_env.sh"
START=$(date +%s)
STUDY="${FU_STUDY:?}"; STAGE="${FU_STAGE:?}"; LIMIT_S="${FU_LIMIT_S:?}"
read -r -a MODELS <<< "${FU_MODELS:-$(fu_models "${STUDY}")}"
PY="$(fu_py "${STUDY}")"
R="${FU_RUNS}/${STUDY}"
mkdir -p "${R}"
STOP=$(( START + LIMIT_S - 600 ))
echo "=== FU ${STUDY} ${STAGE} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${FU_TAG} models=${MODELS[*]} stop=${STOP}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PY}" -c "from wf.research.fu import common as C; r=C.check_frozen(); assert r['ok'], r; print('frozen files', r['n_files'], 'ok')"
case "${STUDY}" in  # the software stack of the study each follow-up follows (review finding 17)
  sbmech|lsmech) "${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v' ;;
  nreg) for m in "${MODELS[@]}"; do "${PY}" -c 'import sys; from wf.research.natcons.score import check_env; b=check_env(sys.argv[1]); print("env", sys.argv[1], b or "ok"); sys.exit(1 if b else 0)' "${m}"; done ;;
esac
case "${STUDY}" in
  sbmech) [[ -s "${R}/gates/items.json" ]] || "${PY}" -m wf.research.fu.sbmech prepare --root "${R}" --sb-root "${FU_SB_ROOT}" ;;
  lsmech) [[ -s "${R}/gates/items.json" ]] || "${PY}" -m wf.research.fu.lsmech prepare --root "${R}" ;;
esac
rc=0
if [[ "${STAGE}" == analyse ]]; then MODELS_SCORE=(); else MODELS_SCORE=("${MODELS[@]}"); fi
for m in ${MODELS_SCORE[@]+"${MODELS_SCORE[@]}"}; do
  if (( $(date +%s) > STOP )); then echo "=== stop before ${m}"; rc=3; break; fi
  set +e
  case "${STUDY}:${STAGE}" in
    sbmech:smoke) "${PY}" -m wf.research.fu.sbmech score --root "${R}" --model "${m}" --stage smoke --limit 2 --stop-epoch "${STOP}" ;;
    sbmech:main)  "${PY}" -m wf.research.fu.sbmech score --root "${R}" --model "${m}" --stage practice --stop-epoch "${STOP}" \
                  && { "${PY}" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['evaluate'] else 10)" "${R}/gates/${m}.json"; g=$?;
                       if (( g == 0 )); then "${PY}" -m wf.research.fu.sbmech score --root "${R}" --model "${m}" --stage eval --stop-epoch "${STOP}";
                       else echo "=== ${m}: practice gate failed; nothing evaluated"; true; fi; } ;;
    lsmech:smoke) "${PY}" -m wf.research.fu.lsmech score --root "${R}" --model "${m}" --partition smoke --stop-epoch "${STOP}" ;;
    lsmech:main)  "${PY}" -m wf.research.fu.lsmech score --root "${R}" --model "${m}" --partition practice --stop-epoch "${STOP}" \
                  && { "${PY}" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['evaluate'] else 10)" "${R}/gates/${m}.json"; g=$?;
                       if (( g == 0 )); then "${PY}" -m wf.research.fu.lsmech score --root "${R}" --model "${m}" --partition evaluation --stop-epoch "${STOP}";
                       else echo "=== ${m}: practice gate failed; nothing evaluated"; true; fi; } ;;
    nreg:smoke)   "${PY}" -m wf.research.fu.nreg score --root "${R}" --model "${m}" --max-states 12 --stop-epoch "${STOP}" ;;
    nreg:main)    "${PY}" -m wf.research.fu.nreg score --root "${R}" --model "${m}" --stop-epoch "${STOP}" ;;
    *) echo "unknown ${STUDY}:${STAGE}"; exit 2 ;;
  esac
  r=$?
  set -e
  echo "=== ${m} exit ${r} $(date)"
  (( r == 0 )) || rc=${r}
done
if [[ "${STAGE}" == smoke ]]; then
  "${PY}" -m "wf.research.fu.${STUDY}" smoke-readout --root "${R}" --models "$(IFS=,; echo "${MODELS[*]}")" || rc=$?
elif [[ "${STAGE}" == analyse || "${rc}" == 0 ]] && [[ ! -e "${R}/analysis/metrics.json" ]]; then
  "${PY}" -m "wf.research.fu.${STUDY}" analyse --root "${R}" --models "$(IFS=,; echo "${MODELS[*]}")" || rc=$?
fi
echo "=== FU END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
