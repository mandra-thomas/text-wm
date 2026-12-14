#!/bin/bash
#SBATCH --job-name=TG-prep
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 0:45:00
# TG prepare (CPU): TG's tests, then the exact references, input hashes and the reused-run record
# (scripts/research/TG_prep.py). Writes refs/prep_ok.json last. Re-running overwrites the prepare record.
source pace/research/TG_env.sh
mkdir -p "$R/refs" "$R/logs"
"$PY" -m pytest -q tests/research/test_TG.py tests/research/test_DR3.py -p no:cacheprovider
"$PY" scripts/research/TG_prep.py --plan "$TG_PLAN" --out "$R/refs"
cat "$R/refs/prep_ok.json"
