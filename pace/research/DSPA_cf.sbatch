#!/bin/bash
#SBATCH --job-name=PAS-CF
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=64G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/DSPA/logs/%x_%j.err
# Priority 2: Actual counterfactual execution on real ALFWorld server.
# Supports CF_MODE=server_1step (CPU only, submit without --gres=gpu) or
#          CF_MODE=server_llm (GPU, starts vLLM Qwen3-8B for H-step continuation).
#
# Required env vars:
#   DSPA_CODE_HINT  /storage/ice1/2/1/gmat3/research/DSPA/gen_exec/<tag>
#   CF_MODE         server_1step | server_llm
#   CF_ITEMS        path to items .jsonl.gz
#   CF_REVERSALS    path to reversals_pv10_<model>.jsonl
#   CF_OUT          output dir
#   CF_LABEL        label string
# Optional:
#   CF_HORIZON      default 5
#   CF_MAX_ITEMS    default 0 (all)
#   CF_MAX_PER_RUN  default 25
#   CF_LIMIT_S      default 3600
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
export XDG_CACHE_HOME="${DSPA_BASE}/.cache"
export VLLM_CACHE_ROOT="${XDG_CACHE_HOME}/vllm"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/torchinductor"
export VLLM_PID_FILE="${DSPA_BASE}/logs/vllm_${SLURM_JOB_ID:-local}.pid"
export ALFWORLD_PID_FILE="${DSPA_BASE}/logs/alfworld_${SLURM_JOB_ID:-local}.pid"
export PYTHONPATH="${DSPA_CODE_HINT}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${XDG_CACHE_HOME}" "${DSPA_BASE}/logs" "${CF_OUT}"

START=$(date +%s)
END="${SLURM_JOB_END_TIME:-$(( START + ${CF_LIMIT_S:-3600} ))}"
STOP=$(( END - 240 ))
cleanup() { stop_vllm || true; stop_alfworld_server || true; }
trap cleanup EXIT

activate_serve
if [[ "${CF_MODE}" == "server_llm" ]]; then
  export VLLM_EXTRA_ARGS="--generation-config vllm --enable-prefix-caching"
  start_vllm || { export VLLM_EXTRA_ARGS="--generation-config vllm"; start_vllm; }
fi

rc=0
while true; do
  start_alfworld_server
  set +e
  python -m wf.research.ds_pa.cf_replay \
    --mode "${CF_MODE}" \
    --items "${CF_ITEMS}" \
    --reversals "${CF_REVERSALS}" \
    --horizon "${CF_HORIZON:-5}" \
    --max-items "${CF_MAX_ITEMS:-0}" \
    --max-per-run "${CF_MAX_PER_RUN:-25}" \
    --stop-epoch "${STOP}" \
    --out-dir "${CF_OUT}" \
    --label "${CF_LABEL}"
  rc=$?
  set -e
  stop_alfworld_server || true
  if (( rc == 4 )); then continue; fi
  break
done
echo "=== CF END $(date) rc=${rc} elapsed $(( $(date +%s) - START ))s"
exit "${rc}"
