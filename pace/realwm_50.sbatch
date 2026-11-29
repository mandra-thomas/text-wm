#!/bin/bash
#SBATCH --job-name=wf-realwm
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100)
#SBATCH --output=logs/realwm_%j.out
#SBATCH --error=logs/realwm_%j.err
#
# Optional, exploratory 50-game real-world-model check. The same pinned Qwen3-8B serves as
# agent and world model; injected controls reuse RQ3's three schedules and yoking.
# Submit all shards with WF_SHARD=0..3, WF_N_SHARDS=4. Each job resumes itself after
# 40 new episodes; run `python -m wf.runs realwm_50_analysis` after all shards complete.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"

if [[ ! -f "${RUNS_DIR}/FILED.txt" ]]; then
  echo "ERROR: ${RUNS_DIR}/FILED.txt missing — refusing to run (protocol §6)." >&2
  exit 2
fi
if [[ "${VLLM_MODEL:-Qwen/Qwen3-8B}" != "Qwen/Qwen3-8B" ]]; then
  echo "ERROR: realwm_50 requires VLLM_MODEL=Qwen/Qwen3-8B for both agent and world model." >&2
  exit 2
fi

echo "=== realwm_50 shard ${WF_SHARD:-config} of ${WF_N_SHARDS:-config} START $(date) host=$(hostname) ==="
# FlashInfer's CUDA extension is ABI-incompatible with the pinned Torch 2.6.0 build here.
# Use vLLM's supported V0 engine, XFormers attention, and native sampling for this run.
export VLLM_USE_V1=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=XFORMERS
cleanup() { stop_vllm || true; stop_alfworld_server || true; }
trap cleanup EXIT
start_vllm
if [[ "${WF_VLLM_PREFLIGHT:-0}" == "1" ]]; then
  start_alfworld_server
  python - <<'PY'
import os
from openai import OpenAI
import requests

client = OpenAI(base_url=os.environ["VLLM_BASE_URL"], api_key="preflight")
result = client.completions.create(
    model="Qwen/Qwen3-8B",
    prompt="Say hello:",
    max_tokens=4,
    temperature=0,
)
assert result.choices and result.choices[0].text
print("vLLM completion preflight: OK")

response = requests.post(f"{os.environ['ALFWORLD_BASE_URL']}/create", timeout=120)
response.raise_for_status()
payload = response.json()
if "error" in payload:
    raise RuntimeError(f"ALFWorld create preflight failed: {payload['error']}")
assert "id" in payload, payload
print(f"ALFWorld project-data preflight: OK (environment {payload['id']})")
PY
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
rc=0
while true; do
  status="${RUNS_DIR}/realwm_50/shard_$(printf '%02d' "${WF_SHARD:-0}")_of_$(printf '%02d' "${WF_N_SHARDS:-4}")/STATUS.md"
  status_before="$(stat -c '%y' "${status}" 2>/dev/null || true)"
  start_alfworld_server
  set +e
  run_wf realwm_50
  rc=$?
  set -e
  stop_alfworld_server || true
  status_after="$(stat -c '%y' "${status}" 2>/dev/null || true)"
  if [[ "${rc}" -eq 1 && -n "${status_after}" && "${status_after}" != "${status_before}" ]] \
    && grep -q '^PARTIAL' "${status}"; then
    export WF_RESUME=1
    continue
  fi
  break
done
echo "=== realwm_50 END $(date) rc=${rc} ==="
exit "${rc}"
