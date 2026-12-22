#!/bin/bash
# PB-COR development job 3 (CPU only, no trained model): the PB-COR tests and the planted confusion and power after the review fixes of 2026-12-22 (size part inside the test, P3 contrast, P4 total regret,
# boundary and no-residual scenarios, four planner-noise levels). Uses the refs of the first development job (design2).
# Submit from the execution checkout of a pushed commit:  cd $ROOT/exec/<name> && sbatch pace/research/PB_COR_dev3.sbatch
#SBATCH -J PB-COR-dev3
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=0:30:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_COR/logs/PB-COR-dev3_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
ROOT=/storage/ice1/2/1/gmat3/research/PB_COR
OUT=$ROOT/dev5
mkdir -p "$OUT"
T0=$(date +%s)
echo "host $(hostname) commit $(git rev-parse HEAD) start $(date)"
[ -z "$(git status --porcelain)" ] || { echo "checkout not clean"; exit 1; }
[ -f "$ROOT/design2/allrefs_LR9_0.5.npz" ] || { echo "design2 refs missing"; exit 1; }
( $PY -m pytest -q tests/research/test_PB_COR.py > "$OUT/pytest.txt" 2>&1; echo "pytest rc=$?" >> "$OUT/pytest.txt" ) &
TP=$!
# planted: no new replicate after minute 22 of the job
BUDGET=$(( 1320 - ( $(date +%s) - T0 ) ))
$PY scripts/research/PB_COR_planted.py --refs "$ROOT/design2" --out "$OUT/planted" --procs 23 --reps 100 --budget $BUDGET > "$OUT/planted.log" 2>&1
echo "planted rc=$? $(( $(date +%s) - T0 ))s"
wait $TP; tail -3 "$OUT/pytest.txt"
echo "end $(date)"
