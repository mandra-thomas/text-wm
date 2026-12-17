#!/bin/bash
#SBATCH --job-name=PAS-GEN
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-a40)
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# Single-pass fresh ALFWorld `withlist` trajectory + 20-sample generator.
# Uses pace/_common.sh for start_vllm (Qwen/Qwen3-8B) and start_alfworld_server (alfworld 0.3.3).
# Restarts the ALFWorld server every GEN_MAX_PER_RUN games (exit 4) while keeping vLLM up.
#
# Required env vars:
#   DSPA_CODE_HINT  /storage/ice1/2/1/gmat3/research/DSPA/exec/<tag>
#   GEN_SPLIT       valid_seen | valid_train
#   GEN_PART        confirmatory | dev
#   GEN_SHARD       i/n
# Optional:
#   GEN_NGAMES      0 = all (default 0)
#   GEN_MAX_PER_RUN games before ALFWorld server restart (default 15)
#   GEN_LIMIT_S     wall limit seconds (default 7200)
set -euo pipefail
cd "${DSPA_CODE_HINT:?}"
export SLURM_SUBMIT_DIR="${DSPA_CODE_HINT}"
export DSPA_BASE="/storage/ice1/2/1/gmat3/research/DSPA"
export RUNS_DIR="${DSPA_BASE}/runs"
export WORD2WORLD_ROOT="/storage/ice1/2/1/gmat3/text-wm/third_party/Word2World"
export ALFWORLD_DATA="/home/hice1/gmat3/.cache/alfworld"
export HF_HOME="/storage/ice1/2/1/gmat3/hfcache"
export TRANSFORMERS_CACHE="/storage/ice1/2/1/gmat3/hfcache"
export HF_HUB_CACHE="/storage/ice1/2/1/gmat3/hfcache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SERVE_ENV="/storage/ice1/2/1/gmat3/text-wm/.envs/serve"
export VLLM_MODEL="Qwen/Qwen3-8B"
export VLLM_MAX_MODEL_LEN=8192

# shellcheck disable=SC1091
source "${DSPA_CODE_HINT}/pace/_common.sh"

# Redirect caches & pid files outside immutable checkout
export XDG_CACHE_HOME="${DSPA_BASE}/.cache"
export VLLM_CACHE_ROOT="${XDG_CACHE_HOME}/vllm"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/torchinductor"
export VLLM_PID_FILE="${DSPA_BASE}/logs/vllm_${SLURM_JOB_ID:-local}.pid"
export ALFWORLD_PID_FILE="${DSPA_BASE}/logs/alfworld_${SLURM_JOB_ID:-local}.pid"
export PYTHONPATH="${DSPA_CODE_HINT}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${XDG_CACHE_HOME}" "${DSPA_BASE}/logs"

START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${GEN_LIMIT_S:-7200} ))}"
STOP=$(( END - 300 ))
OUT="${DSPA_BASE}/gen/${GEN_SPLIT}"
mkdir -p "${OUT}"

echo "=== GEN START $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} split=${GEN_SPLIT} part=${GEN_PART} shard=${GEN_SHARD}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

cleanup() { stop_vllm || true; stop_alfworld_server || true; }
trap cleanup EXIT

activate_serve
export VLLM_EXTRA_ARGS="--generation-config vllm --enable-prefix-caching"
start_vllm || {
  echo "=== Retry start_vllm without --enable-prefix-caching ==="
  export VLLM_EXTRA_ARGS="--generation-config vllm"
  start_vllm
}
python -c "import vllm, requests; print('vllm', vllm.__version__)" || true

rc=0
while true; do
  start_alfworld_server
  set +e
  python -m wf.research.ds_pa.gen_withlist \
    --split "${GEN_SPLIT}" \
    --n-games "${GEN_NGAMES:-0}" \
    --partition "${GEN_PART}" \
    --out "${OUT}" \
    --shard "${GEN_SHARD}" \
    --max-games-per-run "${GEN_MAX_PER_RUN:-15}" \
    --stop-epoch "${STOP}"
  rc=$?
  set -e
  stop_alfworld_server || true
  if (( rc == 4 )); then
    echo "=== Restarting ALFWorld server after batch (vLLM kept alive) $(date)"
    continue
  fi
  break
done

if (( rc == 0 )); then
  sh_idx=$(printf "%02d" "${GEN_SHARD%%/*}")
  tmp="${OUT}/.COMPLETE_${sh_idx}.tmp.$$"; date "+%FT%T%z" > "${tmp}"; mv -f "${tmp}" "${OUT}/COMPLETE_shard${sh_idx}"
fi
echo "=== GEN END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
