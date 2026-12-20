#!/bin/bash
# Submit one EXP3 stage for one model. Usage (from the exec checkout):
#   EXP3_submit.sh <model> smoke
#   EXP3_submit.sh <model> 1 <n_shards>          # Stage 1 shards 0..n-1 (shard 0 also runs the yes/no bridge)
#   EXP3_submit.sh <model> gates                 # CPU, after every Stage 1 DONE marker exists
#   EXP3_submit.sh <model> 2 <n_shards> [conds]  # only after gates_<model>.json says stage2_allowed
#   EXP3_submit.sh analysis                      # CPU, once, after every model is complete / gate-failed / budget
# Required environment: EXP3_BASE, EXP3_PY, EXP3_HF (see EXP3_env.sh), EXP3_STORED (stored yes/no run dir),
#   EXP3_GPU_ARGS_<TYPE> for the model's GPU_TYPE (e.g. EXP3_GPU_ARGS_L40S="-p <partition> --gres=gpu:1 -C <feature>";
#   OR constraints need parentheses), EXP3_CPU_ARGS (partition for the CPU jobs), optional EXP3_TIME (default 4:00:00).
# Variables with commas are passed by prefixing the variable to sbatch --export=ALL, never inside --export.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EXP3_CODE_HINT="${HERE}"
: "${EXP3_BASE:?}" "${EXP3_PY:?}" "${EXP3_HF:?}"
LOGS=(-o "${EXP3_BASE}/logs/%x_%j.out" -e "${EXP3_BASE}/logs/%x_%j.err")
if [[ "${1:-}" == "analysis" ]]; then
  sbatch --export=ALL ${EXP3_CPU_ARGS:?} -t "${EXP3_TIME_ANALYSIS:-6:00:00}" "${LOGS[@]}" "${HERE}/pace/research/EXP3_analysis.sbatch"
  exit 0
fi
MODEL="${1:?model}" STAGE="${2:?stage}" N="${3:-1}" CONDS="${4:-}"
PARAMS="${HERE}/notes/research/paperA_cpu/designs/EXP3_parameters.md"
GPU="$(PYTHONPATH="${HERE}" "${EXP3_PY}" -c 'import sys; from wf.research.ds_pa import exp3_params as P; p=P.load(sys.argv[1]); m=sys.argv[2]; assert m in p["models"], f"{m} not in MODELS"; print(p["GPU_TYPE"][m])' "${PARAMS}" "${MODEL}")"
if [[ "${STAGE}" == "gates" ]]; then
  EXP3_MODEL="${MODEL}" sbatch --export=ALL ${EXP3_CPU_ARGS:?} -t 1:00:00 "${LOGS[@]}" "${HERE}/pace/research/EXP3_gates.sbatch"
  exit 0
fi
VAR="EXP3_GPU_ARGS_${GPU//-/_}"
GARGS="${!VAR:-}"
[[ -n "${GARGS}" ]] || { echo "set ${VAR} (sbatch arguments that select a ${GPU})"; exit 2; }
TIME="${EXP3_TIME:-4:00:00}"
source "${HERE}/pace/research/EXP3_time.sh"
# The clean-stop time must follow the real limit even if SLURM_JOB_END_TIME is absent in the batch environment (m2).
EXP3_LIMIT_S="$(exp3_time_to_s "${TIME}")" || { echo "EXP3_TIME=${TIME} is not a Slurm time string"; exit 2; }
export EXP3_LIMIT_S
SB="${GARGS} -t ${TIME} ${LOGS[*]}"
if [[ "${STAGE}" == "smoke" ]]; then N=1; fi
for (( i=0; i<N; i++ )); do
  EXP3_MODEL="${MODEL}" EXP3_STAGE="${STAGE}" EXP3_SHARD="${i}/${N}" EXP3_CONDS="${CONDS}" EXP3_SBATCH_ARGS="${SB}" \
    sbatch --export=ALL ${SB} "${HERE}/pace/research/EXP3_score.sbatch"
done
