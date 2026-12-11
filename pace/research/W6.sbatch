#!/bin/bash
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=80G
#SBATCH --nice=600
#SBATCH --no-requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W6/logs/%x-%j.out
#
# W6, CPU only. One step per job, named by the first argument (no --export is used):
#   sbatch -J W6-gate  -t ... W6.sbatch gate
#   sbatch -J W6-s1    -t ... -d afterok:<gate>  W6.sbatch s1
#   sbatch -J W6-a1    -t ... -d afterany:<s1>   W6.sbatch a1
#   sbatch -J W6-s2a   -t ... -d afterok:<a1>    W6.sbatch s2a
#   sbatch -J W6-s2b   -t ... -d afterok:<a1>    W6.sbatch s2b
#   sbatch -J W6-final -t ... -d afterany:<s2a>:<s2b> W6.sbatch final
# Every step resumes: finished runs are skipped. The s1, s2a and s2b steps check gate.json (and the expansion gate)
# themselves and do no work if it does not pass.
set -euo pipefail
STEP=${1:?step required}
BASE=/storage/ice1/2/1/gmat3/research/W6
CODE=$BASE/code
OUT=$BASE/out
PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 W6_THREADS=1
cd "$CODE"
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty checkout"; exit 3; }
echo "step $STEP job ${SLURM_JOB_ID:-none} $(date) commit $(git rev-parse HEAD) tag $(git describe --tags --exact-match 2>/dev/null || echo none)"
"$PY" - <<'EOF'
import torch, numpy, scipy, platform
print("torch", torch.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__, platform.processor())
EOF
echo "probes $(sha256sum "$PROBES" | cut -d' ' -f1)"
mkdir -p "$OUT/gate" "$OUT/runs" "$OUT/stage1" "$OUT/analysis"
W=${SLURM_CPUS_PER_TASK:-4}
case "$STEP" in
  gate)
    "$PY" scripts/research/W6_gate.py --root "$OUT/gate" --probes "$PROBES" --out "$OUT/gate.json" --workers "$W" ;;
  s1)
    "$PY" -m wf.research.w6.batch --runlist pace/research/W6_s1.txt --outroot "$OUT/runs" --probes "$PROBES" \
        --workers "$W" --gate "$OUT/gate.json" ;;
  a1)
    "$PY" scripts/research/W6_analysis.py --root "$OUT/runs" --probes "$PROBES" --gate "$OUT/gate.json" --stage 1 \
        --out "$OUT/stage1" --workers "$W" ;;
  s2a|s2b)
    "$PY" -m wf.research.w6.batch --runlist "pace/research/W6_$STEP.txt" --outroot "$OUT/runs" --probes "$PROBES" \
        --workers "$W" --gate "$OUT/gate.json" --expansion-gate "$OUT/stage1/gate2.json" ;;
  final)
    "$PY" scripts/research/W6_analysis.py --root "$OUT/runs" --probes "$PROBES" --gate "$OUT/gate.json" \
        --stage final --out "$OUT/analysis" --workers "$W" ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
echo "step $STEP finished $(date)"
du -sh "$BASE" | tail -1
