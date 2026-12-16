#!/bin/bash
#SBATCH --job-name=PB-IL3-main
#SBATCH -A coc -q coc-ice -p ice-cpu --cpus-per-task=24 --mem=96G --time=8:00:00 --nice=2000 --deadline=2026-12-16T07:00:00
#SBATCH --no-requeue --output=/storage/ice1/2/1/gmat3/research/PB_IL3/logs/%x_%j.out
# the frozen main plan, resumable (finished runs are kept).
# Sharded (SHARD=J/K in the environment; seeds with seed % K == J): output in $ROOT/main_shardJofK, no analysis, marker DONE_shardJofK.
# Unsharded: output in $ROOT/main, the analysis when every run has finished, marker ALL_DONE.
# Run the analysis for a sharded study only after every shard has written its marker (merge the shards' runs/ by symlink into $ROOT/main/runs).
source "$1/pace/research/PB_IL3_env.sh" "$1"
git describe --exact-match --tags HEAD | grep -q '^research-PB-IL3-' || { echo "not at a frozen tag"; exit 1; }
if [[ -n "${SHARD:-}" ]]; then
  OUT=$ROOT/main_shard${SHARD//\//of}
  $PY -m wf.research.il3.run --plan pace/research/PB_IL3_main.jsonl --out $OUT --workers 24 --stop-at $STOP_AT --max-mb 200 --shard $SHARD
  echo "=== END shard $SHARD $(date)"
else
  $PY -m wf.research.il3.run --plan pace/research/PB_IL3_main.jsonl --out $ROOT/main --workers 24 --stop-at $STOP_AT --max-mb 450
  $PY scripts/research/IL3_analysis.py --runs $ROOT/main/runs --population notes/research/PB_IL3_analysis/population_hub.json --dest $ROOT/main/analysis
  echo "=== END $(date)"
fi
