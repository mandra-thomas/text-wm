#!/bin/bash
#SBATCH --job-name=EXP3-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --export=ALL
# CPU only. Runs once, after every model in MODELS has complete Stage 2 scores, failed gates, or is listed in
# ${EXP3_RUNDIR}/not_run_budget.json (design Section 14); the analysis itself refuses otherwise (exit 3), refuses
# while the design constant SECONDARY_FLOOR is unset (exit 4), and refuses mock rows. Inputs: EXP3_STORED.
source "${EXP3_CODE_HINT:?}/pace/research/EXP3_env.sh"
OUTA="${EXP3_BASE}/analysis/${EXP3_RUN}"
[[ ! -e "${OUTA}/metrics.json" ]] || { echo "${OUTA}/metrics.json exists: the analysis runs once; refused"; exit 2; }
mkdir -p "${OUTA}"
"${EXP3_PY}" -m wf.research.ds_pa.exp3_analyze --params "${EXP3_PARAMS}" --run "${EXP3_RUNDIR}" \
  --stored "${EXP3_STORED:?}" --out "${OUTA}"
(cd "${OUTA}" && sha256sum -c SHA256SUMS)
