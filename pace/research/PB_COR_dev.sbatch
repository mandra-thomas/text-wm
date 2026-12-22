#!/bin/bash
# PB-COR development job (CPU only, no trained model, no contrast of a trained model): the PB-COR tests, the exact design
# (with allrefs), the planted confusion and power, and the timing of the untimed unit parts. Submit from the execution
# checkout of a pushed commit:  cd $ROOT/exec/<name> && sbatch pace/research/PB_COR_dev.sbatch
#SBATCH -J PB-COR-dev
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=1:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_COR/logs/PB-COR-dev_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
OUT=$ROOT/dev3
CODE=$(pwd)
mkdir -p "$OUT" "$ROOT/design2"
T0=$(date +%s)
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date)"
[ -z "$(git status --porcelain)" ] || { echo "checkout not clean"; exit 1; }
# 1. tests (one core, beside the design)
( $PY -m pytest -q tests/research/test_PB_COR.py > "$OUT/pytest.txt" 2>&1; echo "pytest rc=$?" >> "$OUT/pytest.txt" ) &
TP=$!
# 2. exact design, allrefs included
$PY scripts/research/PB_COR_design.py --out "$ROOT/design2" --procs 23 > "$OUT/design.log" 2>&1; echo "design rc=$? $(( $(date +%s) - T0 ))s"
$PY - <<PYEOF
import json, numpy as np
a = json.load(open("$ROOT/design/design_learners.json")); b = json.load(open("$ROOT/design2/design_learners.json"))
for g in ("LR1", "LR9"):
    print(g, "probe sha equal:", a[f"probes_sha_{g}"] == b[f"probes_sha_{g}"])
    x, y = np.load(f"$ROOT/design/refs_{g}.npz"), np.load(f"$ROOT/design2/refs_{g}.npz")
    print(g, "refs max abs diff:", max(float(np.abs(x[k] - y[k]).max()) for k in ("int", "obs")))
PYEOF
wait $TP; tail -3 "$OUT/pytest.txt"
# 3. timing of data preparation and plan readings (node-local cache)
CACHE=${TMPDIR:-/tmp}/pbcor_timing_$SLURM_JOB_ID
$PY scripts/research/PB_COR_timing.py --refs "$ROOT/design2" --cache "$CACHE" --root "$OUT/timing_root" --out "$OUT/timing.json" --procs 24 > "$OUT/timing.log" 2>&1
echo "timing rc=$? $(( $(date +%s) - T0 ))s"; rm -rf "$CACHE" "$OUT/timing_root"
# 4. planted confusion and power: no new replicate after minute 45 of the job
BUDGET=$(( 2700 - ( $(date +%s) - T0 ) ))
$PY scripts/research/PB_COR_planted.py --refs "$ROOT/design2" --out "$OUT/planted" --procs 24 --reps 100 --budget $BUDGET > "$OUT/planted.log" 2>&1
echo "planted rc=$? $(( $(date +%s) - T0 ))s"
echo "end $(date)"
