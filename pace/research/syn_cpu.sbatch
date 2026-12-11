#!/bin/bash
#SBATCH --job-name=SYN-analysis
#SBATCH --no-requeue
#SBATCH --nice=600
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/storage/ice1/2/1/gmat3/research/SYN/logs/SYN_cpu_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/SYN/logs/SYN_cpu_%j.err
#
# The analysis and report job (notes/research/synthetic_tsys_design.md section 8). Submit with -A coc -q coc-ice -p ice-cpu, an
# explicit -t, after every main job (afterany). Writes R/analysis: metrics.json, report.md, SHA256SUMS. If the gate did
# not pass, the report says that the main run did not start (a reported result, not a bypass).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SYN
CODE=${R}/code
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export PYTHONPATH=${CODE} XDG_CACHE_HOME=${R}/.cache
unset WF_MOCK_SCORE WF_MOCK_ENV WF_MOCK_AGENT
cd "${CODE}"
TAG=$(git describe --tags --exact-match --match 'research-SYN-design-frozen-*' HEAD 2>/dev/null) || { echo "HEAD is not a SYN freeze tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
echo "=== SYN analysis START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${TAG} commit=$(git rev-parse HEAD) ==="
V=${SYN_VERSION:?}
"${PY}" -m wf.research.syn.analysis --root "${R}" --items "${R}/items/items_${V}.jsonl" --version "${V}" \
  --items-sha "$(cat "${R}/items/items_${V}.sha256")" --models "${SYN_MODELS:?}" --out "${R}/analysis" \
  --pilot-gate "${R}/gates/gate.json" --tag "${TAG}"
echo "=== SYN analysis END $(date) ==="
