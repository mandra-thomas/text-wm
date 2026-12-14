#!/bin/bash
#SBATCH --job-name=DR3p-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#
# DR3p analysis (notes/research/DR3p_design.md, sections 6 to 8 and 12). CPU. Runs after the GPU job ends, whatever
# its exit (afterany): units not done are listed in the report; tests run first (fatal).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3p
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3p-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR3p freeze tag"; exit 3; }
COMMIT=$(git rev-parse HEAD)
RUN=$R/run_$VERSION
"$PY" -m pytest -q tests/research/test_DR3p.py 2>&1 | tail -3
"$PY" -m wf.research.dr3p.analysis --run "$RUN" --refs "$RUN/refs" \
    --dr3-metrics /storage/ice1/2/1/gmat3/research/DR3/analysis/DR3_metrics.json --commit "$COMMIT" --procs 22    # the run's commit is read from refs/prep_ok.json
cat "$RUN/analysis/SHA256SUMS"
echo "analysis end $(date)"
