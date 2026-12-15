#!/bin/bash
#SBATCH --job-name=PB-IL3-cal
#SBATCH -A coc -q coc-ice -p ice-cpu --cpus-per-task=24 --mem=96G --time=3:00:00 --nice=2000 --deadline=2026-12-16T21:00:00
#SBATCH --no-requeue --output=/storage/ice1/2/1/gmat3/research/PB_IL3/logs/%x_%j.out
# competence calibration (frozen policy, same-information collector) and the unlimited-learner reference
source "$1/pace/research/PB_IL3_env.sh" "$1"
mkdir -p $ROOT/plans
$PY scripts/research/IL3_plans.py calibration $ROOT/plans/calibration.jsonl
for s in "0.1 0.25" "0.25 0.5"; do set -- $s
  $PY scripts/research/IL3_plans.py main $ROOT/plans/pop_$1.jsonl share=$1 share_hi=$2
  $PY -m wf.research.il3.population --plan $ROOT/plans/pop_$1.jsonl --out $ROOT/population/population_$1.json --workers 24
done
echo "population done $(date)"
$PY -m wf.research.il3.run --plan $ROOT/plans/calibration.jsonl --out $ROOT/calibration --workers 24 --stop-at $STOP_AT --max-mb 300 || echo "INCOMPLETE"
$PY scripts/research/IL3_analysis.py --calibration $ROOT/calibration/runs --dest $ROOT/calibration/analysis
cat $ROOT/calibration/analysis/calibration.md
echo "=== END $(date)"
