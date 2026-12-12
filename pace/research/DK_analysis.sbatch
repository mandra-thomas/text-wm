#!/bin/bash
#SBATCH --job-name=DK-an
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --nice=300
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/DK/logs/%x-%j.out
# W2's per-run checkpoint metrics with W2's frozen code (separate process, read-only), then the DK analysis and report.
# Runs after the other two jobs whatever their outcome (afterany); the report lists what is missing.
source /storage/ice1/2/1/gmat3/research/DK/code/pace/research/DK_env.sh
W2TAG=$(git -C "$W2/code" describe --exact-match --tags HEAD 2>/dev/null)
[[ "$W2TAG" == "research-W2-design-frozen-2026-12-11" && -z "$(git -C "$W2/code" status --porcelain --untracked-files=no)" ]] \
  || { echo "W2 checkout is not clean at research-W2-design-frozen-2026-12-11 ($W2TAG): W2 curves skipped"; SKIPW2=1; }
if [[ -z "${SKIPW2:-}" && ! -f $OUT/w2_curves.json ]]; then
  ( cd "$W2/code" && PYTHONPATH="$W2/code" "$PY" "$CODE/scripts/research/DK_w2_extract.py" --out "$OUT/w2_curves.json" ) || echo "W2 extraction failed"
fi
PYTHONPATH=$CODE "$PY" scripts/research/DK_analysis.py --b2-runs "$B2/runs" --b2-probes "$B2/probes/probes.jsonl" \
  --out "$OUT/analysis" --b2-base "$OUT/base" --w6 "$OUT/w6" --w2 "$OUT/w2_curves.json" \
  --t0 notes/research/DK_inputs/T0_curves_metrics.json
rc=$?; echo "=== END rc=$rc $(date)"; exit $rc
