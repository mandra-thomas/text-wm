#!/bin/bash
#SBATCH --job-name=natcons-score
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.err
# Matched-state scoring of the natural states (wf/research/natcons/score.py), one or more roster models in sequence on
# one GPU. Set at submission (pace/natcons_submit.sh): NC_MODELS (space-separated tags), NC_RUN (runs/<NC_RUN>/),
# NC_POPS (withlist or withlist,nolist), NC_SHARD (i/n), NC_MAX_STATES (0 = all), NC_LIMIT_S (the -t limit in seconds).
# Each model stops cleanly (exit 3, partial) when its share of the time limit is spent; a resubmission resumes from the
# done markers. Constraint and memory are set per roster at submission (80 GB GPUs for the 27B and 31B models).
source "${NC_CODE:-/storage/ice1/2/1/gmat3/research/natcons/code}/pace/natcons_env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${NC_LIMIT_S:?NC_LIMIT_S must be set at submission}"
read -r -a MODELS <<< "${NC_MODELS:?}"
rc=0
n=${#MODELS[@]}
for k in "${!MODELS[@]}"; do
  m="${MODELS[$k]}"
  left=$(( LIMIT_S - SECONDS - 240 ))
  budget=$(( left / (n - k) ))
  (( budget > 300 )) || { echo "STOP before ${m}: ${left}s left"; rc=3; break; }
  PY=$(py_for "${m}")
  echo "=== ${m} $(date) budget ${budget}s python ${PY}"
  set +e
  "${PY}" -m wf.research.natcons.score --model "${m}" --out "${NC_ROOT}/runs/${NC_RUN:?}/${m}" \
      --pops "${NC_POPS:-withlist}" --shard "${NC_SHARD:-0/1}" --max-states "${NC_MAX_STATES:-0}" --budget-seconds "${budget}"
  r=$?
  set -e
  echo "=== ${m} exit ${r}"
  if (( r != 0 )); then rc=${r}; fi
done
echo "=== END $(date) rc=${rc} elapsed ${SECONDS}s"
exit "${rc}"
