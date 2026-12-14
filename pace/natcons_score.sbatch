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
# serve2 models (qwen3.5-9b, qwen3.8-27b, gemma4-31b-it) are downloaded to node-local disk at the start of their slot
# and hashed against wf/research/natcons/weights_manifests/ (the shared cache holds only their config and tokenizer
# files); the download runs inside the model's time slot. All other models read the offline shared cache.
source "${NC_CODE:-/storage/ice1/2/1/gmat3/research/natcons/code}/pace/natcons_env.sh"
START=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${NC_LIMIT_S:?NC_LIMIT_S must be set at submission}"
MARGIN="${NC_MARGIN:-300}"
RESERVE="${NC_LOAD_RESERVE:-240}"
read -r -a MODELS <<< "${NC_MODELS:?}"
# shared-cache models must resolve offline before any GPU work; serve2 models are downloaded per job (below)
SHARED=(); for m in "${MODELS[@]}"; do [[ "$(weights_of "${m}")" == shared ]] && SHARED+=("${m}"); done
(( ${#SHARED[@]} == 0 )) || check_snapshots "${SHARED[@]}"
LOCAL=""
cleanup_local() { if [[ -n "${LOCAL}" && -d "${LOCAL}" ]]; then rm -rf "${LOCAL:?}"; fi; LOCAL=""; }
trap cleanup_local EXIT
fetch_local() {  # <model> <python>: node-local download, free-space check, SHA-256 against the committed manifest
  cleanup_local
  LOCAL="${TMPDIR:-/tmp}/nc_hf_${SLURM_JOB_ID:-local}_$1"
  mkdir -p "${LOCAL}" "${NC_ROOT}/weights" || return 1
  echo "=== weights: download $1 into ${LOCAL} $(date) ==="
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="${LOCAL}" HF_XET_CACHE="${LOCAL}/xet" \
    "$2" -m wf.research.natcons.weights --model "$1" --cache "${LOCAL}" \
    --out "${NC_ROOT}/weights/$1_${SLURM_JOB_ID:-local}.json" || return 1
  echo "=== weights verified $(date) ==="
}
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
  cache="${HF_HUB_CACHE}"
  if [[ "$(weights_of "${m}")" == local ]]; then
    fetch_local "${m}" "${PY}" || { echo "=== ${m}: download or verification failed"; rc=4; cleanup_local; continue; }
    cache="${LOCAL}"
  fi
  set +e
  HF_HUB_CACHE="${cache}" TRANSFORMERS_CACHE="${cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "${PY}" -m wf.research.natcons.score --model "${m}" --out "${NC_ROOT}/runs/${NC_RUN:?}/${m}" --subset "${subset}" \
      --pops "${NC_POPS:-withlist}" --shard "${NC_SHARD:-0/1}" --max-states "${NC_MAX_STATES:-0}" --stop-epoch "${stop}"
  r=$?
  set -e
  cleanup_local
  echo "=== ${m} exit ${r}"
  if (( r != 0 )); then rc=${r}; fi
done
echo "=== END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
