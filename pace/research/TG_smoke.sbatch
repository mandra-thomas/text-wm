#!/bin/bash
#SBATCH --job-name=TG-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
# TG contrast-blind smoke (GPU, about 8 minutes): one short run of each new arm at the smoke seed, scored on the
# NEUTRAL line only (no aligned or other row exists, so no goal effect can be computed), adapter deleted; then the
# smoke gate (finished, neutral rows only, finite, readable mass, finite loss) and the measured seconds per step.
source pace/research/TG_env.sh
LOCAL=/tmp/tg_${SLURM_JOB_ID:-local}; STABLE=/tmp/tg_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
prep_ok || { echo "prepare record absent, from another commit or another plan: no work done"; exit 0; }
mkdir -p "$R/smoke" "$R/logs"
fetch_backbone
CFG=$("$PY" -c "from wf.research.tg import config as K; print(K.SMOKE_SEED, K.SMOKE_N_TRAIN, K.RECIPE['lr'])") || { echo "config read failed"; exit 3; }
read -r SEED NS LR <<< "$CFG"
for ARM in xp1 rp1_LR9 rp1w_LR9; do
  "$PY" -m wf.research.tg.run --stage D --arm "$ARM" --seed "$SEED" --out "$R/smoke/$ARM" --base "$STABLE" \
      --base-id Qwen/Qwen3-1.7B-Base --probes "$PROBES" --lr "$LR" --n-train "$NS" --n-val 200 --roles neutral \
      --ckpt-fracs --no-keep-adapter < /dev/null || echo "smoke run $ARM failed"
done
grc=0; "$PY" scripts/research/TG_analysis.py smoke-gate "$R/smoke" "$R/smoke/gate_smoke.json" || grc=$?
echo "smoke gate exit $grc $(date)"
exit 0
