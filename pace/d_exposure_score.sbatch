#!/bin/bash
#SBATCH --job-name=D-score
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Workstream D yes/no scores (wf/d_exposure.py, run_d_score). Each job runs the runs in DX_RUNS (space-separated, e.g.
# one model's formats) for the shards in D_SHARDS, one after another (at most 8 queued jobs per workstream);
# in the serve2 stack (notes/research/README.md). Every distinct sampled candidate under the aware, blind, swapped and
# neutral arms; prompts sharing a state's history are scored with the bridge's prefix-cached routine
# (wf/scoring/prefix.py), checked against a full pass on the first state of each job. The job exits without work
# unless gate.json says pass on these exact labels. Design estimate: 0.5-1.5 GPU-hours per model. 3 h per job; a
# cut-off job resumes from its saved states (WF_RESUME=1).
#SBATCH --time=3:00:00
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100)
#SBATCH --output=logs/D_score_%j.out
#SBATCH --error=logs/D_score_%j.err
#
#   DX_RUNS="d_exposure_score_llama3.1-8b" D_SHARDS=0,1 WF_N_SHARDS=2 bash pace/submit.sh d_exposure_score.sbatch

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
RUNS="${DX_RUNS:-${DX_RUN:?set DX_RUNS, e.g. d_exposure_score_llama3.1-8b}}"
for RUN in ${RUNS}; do
  case "${RUN}" in
    d_exposure_score_*) ;;
    *) echo "ERROR: DX_RUNS must hold d_exposure_score_<tag> runs, not ${RUN}" >&2; exit 2 ;;
  esac
done
# serve2, whatever pace.env says SERVE_ENV is; transformers 5 reads HF_HUB_CACHE, pointed at the shared cache.
export SERVE_ENV="${SERVE2_ENV:-/storage/ice1/2/1/gmat3/envs/serve2}"
export HF_HUB_CACHE="${TRANSFORMERS_CACHE}"
activate_serve
python - <<'PY'
import importlib.util, sys
import torch, transformers
if transformers.__version__ != "5.23.0" or not torch.__version__.startswith("2.14.1"):
    sys.exit(f"serve2 expected (transformers 5.23.0, torch 2.14.1), found {transformers.__version__}, {torch.__version__}")
if importlib.util.find_spec("kernels") is not None:
    sys.exit("the kernels package is importable in serve2; refusing")
print("transformers", transformers.__version__, "torch", torch.__version__)
PY
SHARDS="${D_SHARDS:-${WF_SHARD:-0}}"
echo "=== ${RUNS} shards ${SHARDS} of ${WF_N_SHARDS:-config} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
rc=0
for RUN in ${RUNS}; do
  for i in ${SHARDS//,/ }; do
    echo "--- ${RUN} shard ${i} START $(date)"
    WF_SHARD="${i}" run_wf "${RUN}" || rc=$?
    echo "--- ${RUN} shard ${i} END $(date) rc=${rc}"
  done
done
echo "=== END $(date) rc=${rc} ==="
exit "${rc}"
