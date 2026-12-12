# DK shared preamble, sourced by pace/research/DK_*.sbatch. CPU only. No secrets.
set -uo pipefail
export DK=/storage/ice1/2/1/gmat3/research/DK
export CODE=$DK/code OUT=$DK/out
export B2=/storage/ice1/2/1/gmat3/research/B2
export W6=/storage/ice1/2/1/gmat3/research/W6
export W2=/storage/ice1/2/1/gmat3/research/W2
export W6SRC=$DK/ext/w6src_73a6288
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$CODE" || exit 2
HEAD=$(git rev-parse HEAD) || exit 2
TAG=$(git tag --points-at HEAD | grep -E '^research-DK-(design-frozen|deviation)-' | tail -1)
echo "=== ${SLURM_JOB_NAME:-} job ${SLURM_JOB_ID:-none} host $(hostname) start $(date) commit $HEAD tag ${TAG:-none}"
[[ -n "$TAG" ]] || { echo "HEAD is not at a DK frozen tag: no work done"; exit 3; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty checkout: no work done"; exit 3; }
echo "B2 probes $(sha256sum $B2/probes/probes.jsonl)"
mkdir -p "$OUT"
