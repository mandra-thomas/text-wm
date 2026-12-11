#!/bin/bash
#SBATCH --job-name=W6
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --nice=600
#SBATCH --no-requeue
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W6/logs/%x-%j.out
#
# W6, the whole pipeline on one CPU node. Submitted twice, the second dependent on the first (afterany), so a time
# limit or node failure in the first job is picked up by the second and nothing needs a human or a job that submits
# jobs (2 slots in all):
#   J=$(sbatch --parsable pace/research/W6.sbatch) && sbatch --dependency=afterany:$J pace/research/W6.sbatch
set -uo pipefail
BASE=/storage/ice1/2/1/gmat3/research/W6
CODE=$BASE/code
cd "$CODE" || exit 2
HEAD=$(git rev-parse HEAD) || exit 2
TAG=$(git tag --points-at HEAD | grep '^research-W6-design-frozen-' | tail -1)
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $HEAD tag ${TAG:-none}"
[[ -n "$TAG" ]] || { echo "HEAD is not at a frozen W6 tag: no work done"; exit 3; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty checkout"; exit 3; }
echo "probes $(sha256sum /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl)"
mkdir -p "$BASE/out"
if [[ -f "$BASE/out/gate.json" ]]; then   # never continue on results another commit produced
  OLD=$(/storage/ice1/2/1/gmat3/envs/train/bin/python -c "import json; print(json.load(open('$BASE/out/gate.json')).get('git_commit') or '')" 2>/dev/null)
  [[ "$OLD" == "$HEAD" ]] || { echo "out/gate.json was made by commit ${OLD:-unknown}, this is $HEAD: no work done"; exit 4; }
fi
/storage/ice1/2/1/gmat3/envs/train/bin/python -m pip freeze 2>/dev/null > "$BASE/out/pip_freeze_${SLURM_JOB_ID:-0}.txt" \
  || /storage/ice1/2/1/gmat3/envs/train/bin/python -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions())))" > "$BASE/out/pip_freeze_${SLURM_JOB_ID:-0}.txt"
bash pace/research/W6_pipeline.sh "$CODE" "$BASE/out" /storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
