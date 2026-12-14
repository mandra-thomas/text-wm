#!/bin/bash
#SBATCH --job-name=ESv2-score
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#
# ES-v2 goal-line scoring (aligned and other lines), GPU, after Gate E. wf.research.esv2.score refuses unless
# gates/gate_E.json exists, equals its recorded SHA-256 and part 1 passed. Re-checks each kept adapter's SHA-256 and the
# neutral scores of its first 60 probes against the end-of-training scores. Its -t is set by ESv2_submit.sh.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
check_probes
"$PY" -c "
import sys; from pathlib import Path; from wf.research.esv2.score import gate_allows_goal_lines as g
ok, why = g(Path('$R/gates/gate_E.json'), Path('$R/gates/gate_E.json.sha256')); print(why); sys.exit(0 if ok else 3)" \
  || { echo "goal-line scoring refused before any GPU work"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fetch_base
END_EPOCH=$(job_end_epoch)
"$PY" -m wf.research.esv2.score goal --root "$R" --base "$STABLE" --probes "$PROBES" --end-epoch "$END_EPOCH" < /dev/null
echo "score end $(date)"
