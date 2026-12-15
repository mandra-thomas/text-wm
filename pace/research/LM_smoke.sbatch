#!/bin/bash
# LM engineering smoke: measured throughput and memory of one model on one GPU type. Contrast-blind: trains only the
# uncoupled arm, scores the neutral line on DR3's throwaway timing probes.  MODEL, MICRO, STEPS from the environment.
#SBATCH -J LM-smoke
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --deadline=2026-12-16T21:00:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/smoke_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
lm_fetch "$MODEL"
OUT=$LM/smoke/$SLURM_JOB_ID; mkdir -p "$OUT"
for n in ${STEPS:-30}; do
  echo "{\"id\":\"$MODEL/r0_s961_$n\",\"arm\":\"r0\",\"gen\":\"LR1\",\"seed\":961,\"lr\":1e-4,\"n_train\":$((n*64)),\"steps\":$n,\"n_val\":256,\"probes\":\"$LM/../DR3/probes/probes_timing.jsonl\",\"roles\":[\"neutral\"],\"ckpts\":[10],\"keep\":false}"
done > "$OUT/runs.jsonl"
"$PY" -m wf.research.lm.train --runs "$OUT/runs.jsonl" --root "$OUT" --model "$MODEL" --base "$SNAP" --commit "$COMMIT" \
   --stop-at "$STOP_AT" --micro "${MICRO:-64}" --est 60
cat "$OUT"/runs/*/*/run_meta.json "$OUT"/runs/*/*/val.json "$OUT"/runs/*/*/train_meta.json
tail -n 4 "$OUT"/runs/*/*/train_log.jsonl
