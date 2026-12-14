#!/bin/bash
#SBATCH --job-name=DR3p-prep
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -t 0:40:00
#
# DR3p prepare (notes/research/DR3p_design.md, section 10). CPU. Tests at the frozen commit (fatal); then the version's
# version.json and runlist, stratified episode sets and oracle references, and prep_ok.json (which the GPU job's gate
# reads). VERSION (minimal or full) is set by DR3p_submit.sh.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3p
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3p-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR3p freeze tag: no work done"; exit 3; }
COMMIT=$(git rev-parse HEAD)
[[ -n "${VERSION:-}" ]] || { echo "VERSION unset"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $COMMIT tag $TAG version $VERSION $(date)"
RUN=$R/run_$VERSION
mkdir -p "$RUN/refs" "$R/logs"
"$PY" -m pytest -q tests/research/test_DR3p.py 2>&1 | tail -5
"$PY" -m wf.research.dr3p.refs prepare --out "$RUN/refs" --version "$VERSION" --procs 22 --commit "$COMMIT" --tests-passed
cat "$RUN/refs/version.json" "$RUN/refs/prep_ok.json"
echo "prep end $(date)"
