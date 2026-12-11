#!/bin/bash
#SBATCH --job-name=W5-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# W5 analysis and automatic report (CPU). Runs whatever finished (afterany); exits without work if the gate did not pass.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/W5
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE
cd "$CODE"
git rev-parse HEAD
GATE=$R/gate/gate.json
if [[ ! -f "$GATE" ]] || ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$GATE')).get('pass') is True else 1)"; then
  echo "GATE $GATE absent or not passing: no analysis"; exit 0
fi
"$PY" scripts/research/W5_analysis.py --w5-probes $R/probes/w5_probes_LR9.jsonl \
    --b-probes /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl --b-runs /storage/ice1/2/1/gmat3/research/B/runs \
    --rescore $R/rescore --train $R/train --out $R/analysis
ls -la $R/analysis
