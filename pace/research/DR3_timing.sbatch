#!/bin/bash
#SBATCH --job-name=DR3-timing
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#SBATCH -t 0:15:00
#
# DR3 timing smoke (notes/research/DR3_design.md, section 10), at most 0.25 GPU-h. No treatment contrast exists or is
# read: the only model trained is a goal-free one (W6's history-focused tester, stage A, 12,800 episodes, one epoch,
# 200 steps), scored on the neutral line only, on a throwaway probe file (probe seed 2039) that no other DR3 step reads.
# It measures: the backbone download, model load, data generation and tokenization (r0, r0_LR9 and stage-A sizes),
# seconds per training step, neutral-line scoring time, and peak GPU memory. Its adapter is deleted.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/dr3_${SLURM_JOB_ID:-local}
STABLE=/tmp/dr3_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s)
mkdir -p "$LOCAL/hub" "$R/timing" "$R/fetch"
out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
      "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub")
echo "$out" | head -n -1
ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T1=$(date +%s); echo "fetch_sec $((T1-T0))"
"$PY" scripts/research/DR3_timing.py --base "$STABLE" --out "$R/timing/data_timing.json"
T2=$(date +%s); echo "data_timing_sec $((T2-T1))"
"$PY" -m wf.research.dr3.run --stage A --out "$R/timing/goalfree" --base "$STABLE" --base-id Qwen/Qwen3-1.7B-Base \
    --seed 961 --probes "$R/probes/probes_timing.jsonl" --n-train 12800 --n-val 500 --epochs 1 --lr 3e-4 \
    --roles neutral --ckpt-fracs 0.5 --ckpt-sets sighting,retry_pairs --no-keep-adapter < /dev/null
T3=$(date +%s); echo "goalfree_run_sec $((T3-T2))"
"$PY" - "$R/timing" <<'PYEOF'
import json, sys
d = sys.argv[1]
m = json.load(open(f"{d}/goalfree/run_meta.json")); v = json.load(open(f"{d}/goalfree/val.json"))
t = json.load(open(f"{d}/goalfree/train_meta.json"))
print(json.dumps({"gpu": m["gpu"], "load_sec": m["load_sec"], "sec_per_step": m.get("sec_per_step"),
                  "steps": v["steps"], "train_sec": v["train_sec"], "ckpt_score_sec": v["ckpt_score_sec"],
                  "final_score_sec_neutral": m["final_score_sec"], "n_score_rows": m["n_score_rows"],
                  "peak_mem_gb": m.get("peak_mem_gb"), "data_sec_12800": t["data_sec"],
                  "straddle_tokens": t["straddle_tokens"]}, indent=1))
PYEOF
ls "$R/timing/goalfree"
echo "total_sec $(( $(date +%s) - T0 ))"
