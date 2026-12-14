#!/bin/bash
#SBATCH --job-name=natcons-score
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/natcons/logs/%x_%j.err
# Matched-state scoring of the natural states (wf/research/natcons/score.py), one or more roster models in sequence on
# one GPU. Set at submission (pace/natcons_submit.sh): NC_STAGE, NC_MODELS (space-separated tags), NC_RUN
# (runs/<NC_RUN>/), NC_POPS, NC_SHARD (i/n), NC_MAX_STATES (0 = all; otherwise a seeded spread), NC_LIMIT_S (the -t limit
# in seconds), NC_MARGIN (seconds kept free at the end), NC_LOAD_RESERVE (seconds reserved per later model for loading).
# Each model scores until an absolute stop time (job start + limit - margin - reserve for the later models) and then
# exits 3 (partial); a resubmission resumes from the done markers. Models whose natural-candidate scores are archived
# (llama3.1-8b, mistral-7b-v0.3) score the stress candidates and a seeded 10% reproducibility sample only.
source "${NC_CODE:-/storage/ice1/2/1/gmat3/research/natcons/code}/pace/natcons_env.sh"
START=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${NC_LIMIT_S:?NC_LIMIT_S must be set at submission}"
MARGIN="${NC_MARGIN:-300}"
RESERVE="${NC_LOAD_RESERVE:-240}"
read -r -a MODELS <<< "${NC_MODELS:?}"
check_snapshots "${MODELS[@]}"
rc=0
n=${#MODELS[@]}
for k in "${!MODELS[@]}"; do
  m="${MODELS[$k]}"
  later=$(( n - k - 1 ))
  stop=$(( START + LIMIT_S - MARGIN - RESERVE * later ))
  now=$(date +%s)
  if (( now + RESERVE > stop )); then echo "STOP before ${m}: $(( stop - now ))s left"; rc=3; break; fi
  subset=all
  case " llama3.1-8b mistral-7b-v0.3 " in *" ${m} "*) subset="stress+repro" ;; esac
  PY=$(py_for "${m}")
  echo "=== ${m} $(date) stop at $(date -d @"${stop}" 2>/dev/null || echo "${stop}") subset ${subset} python ${PY}"
  set +e
  "${PY}" -m wf.research.natcons.score --model "${m}" --out "${NC_ROOT}/runs/${NC_RUN:?}/${m}" --subset "${subset}" \
      --pops "${NC_POPS:-withlist}" --shard "${NC_SHARD:-0/1}" --max-states "${NC_MAX_STATES:-0}" --stop-epoch "${stop}"
  r=$?
  set -e
  echo "=== ${m} exit ${r}"
  if (( r != 0 )); then rc=${r}; fi
done
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
