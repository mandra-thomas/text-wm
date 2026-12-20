#!/bin/bash
#SBATCH --job-name=EXP3-gates
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --export=ALL
# CPU only, no model: reads every Stage 1 shard of EXP3_MODEL and writes gates_<model>.json (exit 8 if incomplete).
# Prints only gate booleans; shares and counts by condition go to the sealed file (design Section 6, C19).
# Exit 4 while exp3_gates.C4_UNTEMPLATED is unset (C16).
source "${EXP3_CODE_HINT:?}/pace/research/EXP3_env.sh"
MODEL="${EXP3_MODEL:?}"
OUT="${EXP3_RUNDIR}/${MODEL}"
set +e
"${EXP3_PY}" -m wf.research.ds_pa.exp3_score --params "${EXP3_PARAMS}" --model "${MODEL}" --stage gates \
  --out "${OUT}" --items "${EXP3_CODE}/data/ds_pa/withlist_fresh_v1.jsonl.gz"
rc=$?
set -e
if (( rc == 0 )); then date "+%FT%T%z" > "${OUT}/DONE_gates"; fi
exit "${rc}"
