#!/bin/bash
# QFL test 7, reading-probability part (CPU only). Run from a copy of the code at the commit under test:
#   CODE=<copy of the repository> RUNS=<DSPA runs dir holding dscl_depdag/> OUT=<output dir> \
#     sbatch --export=ALL -o <OUT>/qflreadprob_%j.log pace/research/QFL_readprob.sbatch
# Pass: the last log line reads "pass: True"; details in $OUT/qfl_readprob.json (outside_mc_tolerance, not_exactly_one_reading).
#SBATCH -J qflreadprob
#SBATCH -p ice-cpu
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
set -euo pipefail
: "${CODE:?}" "${RUNS:?}" "${OUT:?}"
PY=${PY:-/storage/ice1/2/1/gmat3/envs/serve2/bin/python}
cd "$CODE"
git rev-parse HEAD 2>/dev/null || true
sha256sum notes/research/paperA_cpu/designs/QFL_readings_spec.py tests/data/qfl_v4_reading_probs.json
mkdir -p "$OUT"
"$PY" -m wf.research.qfl.readprob --runs "$RUNS" --out "$OUT/qfl_readprob.json" --nds 200 --workers 8
echo "exit $?"
