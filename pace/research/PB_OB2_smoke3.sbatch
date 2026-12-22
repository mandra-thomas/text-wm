#!/bin/bash
#SBATCH --job-name=PB-OB2-smoke3
#SBATCH --no-requeue
#SBATCH --partition=ice-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --constraint="(gpu-h100|gpu-h200)"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:05:00
# PB-OB2 smoke 3 (notes/research/PB_OB2_smoke3_design.md): contrast-blind competence smoke of Qwen3-1.7B-Base, recipe
# ladder D3 then (only if no format is competent at D3) the study's R2; OB2's world, formats stated and old,
# seeds 1 and 2. No goal line is ever rendered, trained or scored.
# Time (design section 9): upper estimate 93 min for the CPU steps and rung 1, plus 94 min for rung 2 (runs at OB's
# measured 883 s per 40,000 passes), plus about 10 min of bootstrap and breakdowns, 197 min in all; 4:05 is 1.24 x that
# (rung 1 only: 2.5 x). The train loop stops
# before a run that would not fit; the one resubmission finishes it. CPU steps run on the GPU node (design section 9).
# Resumable: data, check and every run leave DONE markers; resubmit the SAME tag to finish. The run folder is named by
# the commit, so a new commit starts clean.  Submit from the immutable checkout:
#   cd $R/exec/<tag> && OB2_CODE=$PWD sbatch pace/research/PB_OB2_smoke3.sbatch
source "${OB2_CODE:?}/pace/research/PB_OB2_common.sh"      # set -euo pipefail
tag_check
ROOT=$R/smoke3/$(git rev-parse --short=12 HEAD); mkdir -p "$ROOT" "$R/logs"
echo "commit $(git rev-parse HEAD)" > "$ROOT/COMMIT.$$"; mv "$ROOT/COMMIT.$$" "$ROOT/COMMIT"
rc=0; "$CPU_PY" -m pytest -q -p no:cacheprovider tests/research/test_ob2_smoke3.py > "$ROOT/tests.log" 2>&1 || rc=$?
tail -3 "$ROOT/tests.log"
[[ $rc -eq 0 ]] || { echo "smoke-3 tests fail (exit $rc): no work done"; exit 4; }
DEV_SHA=$R/dev/data/practice.sha; [[ -f $DEV_SHA ]] || { echo "no development practice.sha: no work done"; exit 6; }
"$CPU_PY" -m wf.research.ob2.smoke3 data "$ROOT" --workers 8 --dev-sha "$DEV_SHA"       # exits nonzero on a SHA mismatch
rc=0; "$CPU_PY" -m wf.research.ob2.smoke3 check "$ROOT" > "$ROOT/check.log" 2>&1 || rc=$?
tail -60 "$ROOT/check.log"
[[ $rc -eq 0 ]] || { echo "check invalid or failed (exit $rc): no run trains"; exit 5; }
LOCAL=/tmp/pbob2s3_${SLURM_JOB_ID:-local}; trap 'rm -rf "$LOCAL"; true' EXIT
export HF_HOME=$LOCAL/hf XDG_CACHE_HOME=$LOCAL/xdg TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=8
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_qwen
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
END=$(( $(job_end_epoch) - 120 ))
rc=0; "$TRAIN_PY" -u -m wf.research.ob2.smoke3 train "$ROOT" --base "$BASE" --end-epoch "$END" || rc=$?
"$CPU_PY" -m wf.research.ob2.smoke3 summary "$ROOT" > "$ROOT/summary.log" 2>&1 || true   # also after a crash
tail -60 "$ROOT/summary.log"
[[ $rc -eq 0 ]] || { echo "train failed (exit $rc): summary written; one resubmission of the same tag"; exit 7; }
echo "end $(date)"; du -sh "$ROOT"
