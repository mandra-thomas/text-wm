#!/bin/bash
#SBATCH --job-name=W8LM-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)
# W8LM GPU stages (notes/research/W8LM_design.md, section 7). MODE=smoke: CPU preparation, the smoke of all four models,
# then the gate (gate.json). MODE=main: the closed loop of the eligible models; does nothing unless gate.json passes at
# this commit. Variables go before the command: MODE=smoke RUN_DIR=... sbatch --export=ALL ... (never
# --export=ALL,VAR=...). Every unit is saved when it finishes; a rerun skips finished units.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8LM
CODE=$ROOT/code
RUN=${RUN_DIR:?RUN_DIR must be set}
BUDGET_MIN=${BUDGET_MIN:?BUDGET_MIN must be set}
PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE XDG_CACHE_HOME=$ROOT/.cache TOKENIZERS_PARALLELISM=false
cd "$CODE"
HEAD=$(git rev-parse HEAD)
echo "MODE=$MODE RUN=$RUN BUDGET_MIN=$BUDGET_MIN commit $HEAD host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$RUN"
case "$MODE" in
  smoke)
    "$PY" -m wf.research.w8lm.prep --out "$RUN/prep"
    "$PY" -m wf.research.w8lm.run smoke --run "$RUN" --probes "$PROBES" --device cuda --bs 32 --budget-min "${SMOKE_MIN:-45}"
    "$PY" -m wf.research.w8lm.gate --run "$RUN" --budget-min "$BUDGET_MIN" ;;
  main)
    if ! "$PY" -c "import json,sys; g=json.load(open('$RUN/gate.json')); sys.exit(0 if g.get('pass') is True and g.get('commit')=='$HEAD' else 1)"; then
      echo "gate.json absent, not passing, or from another commit: no work done"; exit 0
    fi
    "$PY" -m wf.research.w8lm.run main --run "$RUN" --probes "$PROBES" --budget-min "$BUDGET_MIN" --device cuda --bs 32 ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
