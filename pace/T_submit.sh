#!/bin/bash
# Study T chain (notes/research/T_stages_design.md, section 9): smoke (GPU) -> smoke gate (CPU) -> three main GPU jobs
# (each checks gates/smoke_gate.json itself) -> analysis (CPU, after all three end, whatever their state). Run from the
# ICE checkout at the freeze tag. Reserve the worst case in the shared ledger BEFORE running this (sum of -t below).
# Variables go before sbatch, never inside --export=ALL,... (commas).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs /storage/ice1/2/1/gmat3/research/T/logs
PYK() { /storage/ice1/2/1/gmat3/envs/train/bin/python -c "from wf.research.T import config as K; $1"; }
hm() { python3 -c "import sys; h=float(sys.argv[1]); print(f'{int(h)}:{int(round((h-int(h))*60)):02d}:00')" "$1"; }
SMOKE_UNITS=$(PYK "print(' '.join(K.smoke_units()))")
SMOKE_T=$(hm "$(PYK "print(K.SMOKE['time_h'])")")
LIMIT=$(PYK "print(K.SMOKE['limit_pairs'])")
S=$(T_UNITS="${SMOKE_UNITS}" T_LIMIT="${LIMIT}" sbatch --parsable --export=ALL --job-name=T-smoke -t "${SMOKE_T}" pace/T_gpu.sbatch)
G=$(T_MODE=smoke-gate sbatch --parsable --export=ALL --job-name=T-gate -t 0:30:00 --dependency=afterany:${S} pace/T_cpu.sbatch)
MAINS=()
for job in olmo7b tulu small; do
  U=$(PYK "print(' '.join(K.MAIN_JOBS['${job}']['units']))")
  TT=$(hm "$(PYK "print(K.MAIN_JOBS['${job}']['time_h'])")")
  # --kill-on-invalid-dep: if the gate job itself crashes, the mains are cancelled and the analysis still runs
  M=$(T_UNITS="${U}" sbatch --parsable --kill-on-invalid-dep=yes --export=ALL --job-name="T-main-${job}" -t "${TT}" --dependency=afterok:${G} pace/T_gpu.sbatch)
  MAINS+=("${M}")
done
DEP=$(IFS=:; echo "${MAINS[*]}")
AN=$(T_MODE=analyse sbatch --parsable --export=ALL --job-name=T-analysis -t 4:00:00 --dependency=afterany:${DEP} pace/T_cpu.sbatch)
echo "smoke ${S} (${SMOKE_T}); gate ${G}; main ${MAINS[*]}; analysis ${AN}" | tee -a "/storage/ice1/2/1/gmat3/research/T/logs/submit_$(date +%Y%m%dT%H%M%S).log"
