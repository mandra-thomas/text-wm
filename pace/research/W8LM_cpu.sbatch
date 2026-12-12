#!/bin/bash
#SBATCH --job-name=W8LM-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
# W8LM CPU stages. MODE=tests: the CPU test suite (both files; the torch file uses tiny random models and the cached
# tokenizers, no weights). MODE=gate: the gate alone (deviation W8LM-D1). MODE=analysis: RUN/analysis (metrics.json,
# report.md, SHA256SUMS), whatever ran before.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W8LM
CODE=$ROOT/code
PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE XDG_CACHE_HOME=$ROOT/.cache OMP_NUM_THREADS=4
cd "$CODE"
echo "MODE=$MODE commit $(git rev-parse HEAD) host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
case "$MODE" in
  tests)
    "$PY" -m pytest -q -p no:cacheprovider tests/research/test_w8lm.py tests/research/test_w8lm_torch.py ;;
  gate)
    # deviation W8LM-D1: the gate alone, on smoke and preparation outputs written at SMOKE_COMMIT
    RUN=${RUN_DIR:?RUN_DIR must be set}
    "$PY" -m wf.research.w8lm.gate --run "$RUN" --budget-min "${BUDGET_MIN:?}" --smoke-commit "${SMOKE_COMMIT:?}" ;;
  analysis)
    RUN=${RUN_DIR:?RUN_DIR must be set}
    mkdir -p "$RUN/analysis"
    if [ -f "$RUN/smoke_sha256_before_D1.txt" ]; then           # deviation D1: checked first, whatever follows
      CHK="$RUN/analysis/smoke_sha256_check_D1.txt"
      { (cd "$RUN" && sha256sum -c smoke_sha256_before_D1.txt) && echo "CONTENTS: unchanged" || echo "CONTENTS: CHANGED"
        (cd "$RUN" && find smoke prep -type f | sort) > "$RUN/analysis/smoke_files_after_D1.txt"
        if cmp -s "$RUN/smoke_files_before_D1.txt" "$RUN/analysis/smoke_files_after_D1.txt"; then echo "FILE LIST: unchanged"
        else echo "FILE LIST: CHANGED"; fi; } > "$CHK" 2>&1 || true
      tail -2 "$CHK"
    fi
    "$PY" -m wf.research.w8lm.analysis --run "$RUN" --out "$RUN/analysis" --probes "$PROBES"
    if [ -f "$RUN/analysis/smoke_sha256_check_D1.txt" ]; then
      (cd "$RUN/analysis" && sha256sum smoke_sha256_check_D1.txt smoke_files_after_D1.txt >> SHA256SUMS)
    fi ;;
  *) echo "unknown MODE"; exit 2 ;;
esac
echo "done $(date)"
