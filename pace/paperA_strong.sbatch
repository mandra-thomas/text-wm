#!/bin/bash
#SBATCH --job-name=PA67-strong
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=ice-gpu
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PA67/logs/strong_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PA67/logs/strong_%j.err
#
# Deviation D1 (notes/research/paperA_alfworld_validity_deviation_D1.md): one contemporary model (PA_MODEL) of the
# `strong` tier on the frozen items, submitted only by pace/paperA_submit.sh from the immutable per-tag exec dir (it
# sets --constraint, --mem, --time, --deadline, --nice and PA_CODE). Stages, each resumable with an atomic marker:
#   1 node-local weights: the pinned snapshot downloaded to this node, hashed against the committed manifest (wave B
#     route A, as research/paperA-legit-semantic pace/LS_gpu.sbatch); removed at exit;
#   2 gen: practice partition and gates (neutral line), then Study 7 generations, the priority output: greedy under
#     the aligned and swapped lines on every scored item, the validity subset's neutral greedy and samples -> GEN_DONE;
#   3 Qwen3.8 27B only (PA_WITH_THINK=1): the reasoning condition, thinking on, the trace kept and the final answer
#     parsed, on the same download -> runs/qwen3.8-27b-think/DONE;
#   4 score (unless PA_STRONG_SCOPE=gen): Study 6 scores on every item and arm -> DONE.
# Outputs go to runs/<model>/ under the PA67 root; a folder made by another commit or tier is refused (run_meta).
source "${PA_CODE:?PA_CODE is set by the submit helper}/pace/paperA_env.sh"
gate_pass "${PA_ROOT}/gates/data_gate.json" || { echo "data gate not passed"; exit 1; }
python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("deviation") == "D1" else 1)' \
  "${PA_ROOT}/gates/data_gate.json" || { echo "the data gate is not D1's (120 games): refused"; exit 1; }
M="${PA_MODEL:?}"; T=strong
[[ "${M}" != qwen3.8-27b-think ]] || { echo "the reasoning condition runs inside qwen3.8-27b's job (PA_WITH_THINK=1)"; exit 2; }
serve2_check
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LOCAL=""
cleanup() { [[ -n "${LOCAL}" && -d "${LOCAL}" ]] && rm -rf "${LOCAL:?}"; return 0; }
trap cleanup EXIT
W=$(python -c "from wf.paperA import models as M; print(M.weights_tag('${M}'))")
LOCAL="${TMPDIR:-/tmp}/pa67_hf_${SLURM_JOB_ID:-local}"
mkdir -p "${LOCAL}"
export HF_HUB_CACHE="${LOCAL}" HF_XET_CACHE="${LOCAL}/xet" WF_WEIGHTS=local
export WF_WEIGHTS_RECORD="${PA_ROOT}/logs/prefetch_${M}_${SLURM_JOB_ID:-local}.json"
echo "=== downloading ${W} to ${LOCAL} $(date) ==="
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -m wf.tools.prefetch_models "${W}" --cache "${LOCAL}" --node-local \
  --out "${WF_WEIGHTS_RECORD}"
echo "=== download and hash check done $(date) ==="
if [[ -f "${PA_ROOT}/runs/${M}/GEN_DONE" ]]; then echo "gen stage already done"; else
  python -m wf.paperA.run full --model "${M}" --root "${PA_ROOT}" --tier "${T}" --stage gen
fi
if [[ "${PA_WITH_THINK:-0}" == 1 && "${M}" == qwen3.8-27b ]]; then
  echo "=== reasoning condition $(date) ==="
  python -m wf.paperA.run full --model qwen3.8-27b-think --root "${PA_ROOT}" --tier "${T}"
fi
if [[ "${PA_STRONG_SCOPE:-full}" == full ]]; then
  python -m wf.paperA.run full --model "${M}" --root "${PA_ROOT}" --tier "${T}" --stage score
fi
echo "=== PA67 strong ${M} END $(date) ==="
