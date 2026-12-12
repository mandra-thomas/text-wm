#!/bin/bash
#SBATCH --job-name=W8LMb-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
# W8LMb CPU stages. MODE=tests: W8LM's and W8LMb's test files. MODE=analysis: RUN/analysis (W8LM's analysis of the
# rules-free run, the key secondary against W8LM's run1, the outcome reading).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8LM
CODE=$ROOT/code_b
PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=4
cd "$CODE"
echo "MODE=$MODE commit $(git rev-parse HEAD) host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
case "$MODE" in
  tests)
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8lm.py tests/research/test_w8lm_torch.py tests/research/test_w8lmb.py ;;
  analysis)
    RUN=${RUN_DIR:?RUN_DIR must be set}
    "$PY" -m wf.research.w8lmb.analysis --run "$RUN" --ref-run "$ROOT/run1" --out "$RUN/analysis" --probes "$PROBES" ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
