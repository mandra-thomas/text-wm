#!/bin/bash
# Study T chain (notes/research/T_stages_design.md, section 9): smoke (GPU) -> two main GPU jobs, which start when the
# smoke ends in any state, evaluate the smoke gate themselves and do no work if it fails; the first main job to start
# submits the analysis (CPU, after both mains). At most THREE of the account's job slots at any time. Run from the ICE
# checkout at the freeze tag, after reserving the worst case (the sum of -t) in the shared ledger.
# Variables go before sbatch, never inside --export=ALL,... (commas).
set -euo pipefail
cd "$(dirname "$0")/.."
T_ROOT=/storage/ice1/2/1/gmat3/research/T
mkdir -p logs "${T_ROOT}/logs" "${T_ROOT}/gates"
SUB="${T_ROOT}/gates/submitted.txt"
[[ ! -e "${SUB}" ]] || { echo "already submitted: $(cat "${SUB}")"; exit 1; }
[[ ! -e "${T_ROOT}/gates/analysis_job.txt" ]] || { echo "an old analysis marker exists: refused"; exit 1; }
# the whole chain or nothing: a refusal half-way would leave a smoke without its main jobs
N=$(squeue -h -u "${USER}" | wc -l)
[[ "${N}" -le 47 ]] || { echo "${N} jobs already held of 50: no room for three; try again later"; exit 3; }
date '+%FT%T' > "${T_ROOT}/gates/chain_start.txt"
echo "the analysis job of the chain submitted $(date) has not been submitted yet" > "${T_ROOT}/logs/ANALYSIS_NOT_SUBMITTED"
PYK() { /storage/ice1/2/1/gmat3/envs/train/bin/python -c "from wf.research.T import config as K; $1"; }
hm() { python3 -c "import sys; h=float(sys.argv[1]); print(f'{int(h)}:{int(round((h-int(h))*60)):02d}:00')" "$1"; }
SMOKE_UNITS=$(PYK "print(' '.join(K.smoke_units()))")
SMOKE_T=$(hm "$(PYK "print(K.SMOKE['time_h'])")")
LIMIT=$(PYK "print(K.SMOKE['limit_pairs'])")
S=$(T_UNITS="${SMOKE_UNITS}" T_LIMIT="${LIMIT}" sbatch --parsable --export=ALL --job-name=T-smoke -t "${SMOKE_T}" pace/T_gpu.sbatch)
echo "smoke ${S} (${SMOKE_T})" | tee "${SUB}"
for job in A B; do
  U=$(PYK "print(' '.join(K.MAIN_JOBS['${job}']['units']))")
  TT=$(hm "$(PYK "print(K.MAIN_JOBS['${job}']['time_h'])")")
  M=$(T_UNITS="${U}" sbatch --parsable --export=ALL --job-name="T-main-${job}" -t "${TT}" --dependency=afterany:${S} pace/T_gpu.sbatch)
  echo "main ${job} ${M} (${TT}) afterany ${S}" | tee -a "${SUB}"
done
