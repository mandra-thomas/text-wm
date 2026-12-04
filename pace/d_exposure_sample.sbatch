#!/bin/bash
#SBATCH --job-name=D-sample
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# Workstream D sampling (wf/d_exposure.py, notes/research/D_exposure_design.md): Stage 1b's sampler with the admissible
# list removed from the agent's prompt. 8 shards of the 134 games (about 370 states each; per state one request of 32
# completions and one greedy completion); each job runs the shards listed in D_SHARDS one after another with one vLLM
# and one ALFWorld server (at most 8 queued jobs per workstream). Design estimate: 3.5-5 GPU-hours for all shards. The
# time limit is set at submission from the smoke's rates; a cut-off shard resumes from its saved states
# (WF_RESUME=1), never resampling a saved state.
#SBATCH --time=3:00:00
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
# Any free L40S, A40 or A100 (as Stage 1b); brackets because ICE appends &cuda13 to the constraint.
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100)
#SBATCH --output=logs/D_sample_%j.out
#SBATCH --error=logs/D_sample_%j.err
#
# Submitted by pace/d_exposure_submit.sh (smoke or full chain), or by hand:
#   DX_RUN=d_exposure_sample_smoke bash pace/submit.sh d_exposure_sample.sbatch
#   DX_RUN=d_exposure_sample D_SHARDS=0,1,2,3 WF_N_SHARDS=8 bash pace/submit.sh d_exposure_sample.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"

if [[ ! -f "${RUNS_DIR}/FILED.txt" ]]; then
  echo "ERROR: ${RUNS_DIR}/FILED.txt missing — refusing to run (protocol §6)." >&2
  exit 2
fi
# Base weights come only from the shared cache (notes/research/README.md, Storage): never a copy in this checkout.
if [[ "${HF_HOME:-}" != "/storage/ice1/2/1/gmat3/hfcache" ]]; then
  echo "ERROR: HF_HOME must be the shared cache /storage/ice1/2/1/gmat3/hfcache, not ${HF_HOME:-unset}" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN="${DX_RUN:?set DX_RUN to d_exposure_sample or d_exposure_sample_smoke}"
case "${RUN}" in
  d_exposure_sample|d_exposure_sample_smoke) ;;
  *) echo "ERROR: DX_RUN must be a d_exposure_sample run, not ${RUN}" >&2; exit 2 ;;
esac
SHARDS="${D_SHARDS:-${WF_SHARD:-0}}"
echo "=== ${RUN} shards ${SHARDS} of ${WF_N_SHARDS:-config} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
cleanup() { stop_vllm || true; stop_alfworld_server || true; }
trap cleanup EXIT
# vLLM's own sampling defaults, not the model's generation_config.json (as Stage 1b); every sampling parameter is also
# sent with each request, and the version is recorded in each shard's metrics.json.
export VLLM_EXTRA_ARGS="--generation-config vllm"
start_vllm
python -c "import vllm; print('vllm', vllm.__version__)" || true
nvidia-smi --query-gpu=name,memory.total --format=csv || true
start_alfworld_server
rc=0
for i in ${SHARDS//,/ }; do
  echo "--- shard ${i} START $(date)"
  WF_SHARD="${i}" run_wf "${RUN}" || rc=$?
  echo "--- shard ${i} END $(date) rc=${rc}"
done
echo "=== ${RUN} END $(date) rc=${rc} ==="
exit "${rc}"
