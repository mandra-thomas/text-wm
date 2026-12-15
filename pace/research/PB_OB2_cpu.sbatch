#!/bin/bash
#SBATCH --job-name=PB-OB2-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
# Tests, items, episodes (calibration seeds first), CPU gate, planted learners, power.
source "${OB2_CODE:?}/pace/research/PB_OB2_common.sh"
tag_check
"$CPU_PY" -m pytest -q -p no:cacheprovider tests/research/test_ob2.py 2>&1 | tail -5
"$TRAIN_PY" -m pytest -q -p no:cacheprovider tests/research/test_ob2.py 2>&1 | tail -5
"$CPU_PY" -m wf.research.ob2.build data "$R" --seeds 31 32 --workers 24
"$CPU_PY" -m wf.research.ob2.build data "$R" --seeds $(seq 41 52) --workers 24
"$CPU_PY" -m wf.research.ob2.build gate "$R" --seeds $(seq 41 52) --workers 8
"$CPU_PY" -m wf.research.ob2.analysis planted "$R" "$R/gates/planted.json" > "$R/logs/planted.log" 2>&1
"$CPU_PY" -m wf.research.ob2.analysis power "$R/gates/power.json" > "$R/logs/power.log" 2>&1
echo "end $(date)"; du -sh "$R"
