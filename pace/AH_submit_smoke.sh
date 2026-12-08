#!/bin/bash
# Stage 1 (smoke) chain, run from the AH checkout after the freeze: the smoke loop (two train games, every arm, Qwen3-8B,
# none with k = 3), the cache check and the label check (CPU, after it), the A/A rerun with caches off (a separate GPU
# job, so possibly another node), the smoke gate and the A/A comparison. Six jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/storage/ice1/2/1/gmat3/research/AH
SM=smoke_$(git rev-parse --short HEAD)  # D-AH4: a fresh folder per commit
ALL=none,r1_oracle,r1_blind,r1_aware,r1_blind_cal,r1_aware_cal,r1_neutral,r2_blind,r2_aware,r2_blind_cal,r2_aware_cal,s_blind,s_aware,s_blind_cal,s_aware_cal,s_planted,s_planted_half,s_oracle
CAL=wf/agent_harm/smoke_calibration.json
S=(--account=coc --qos=coc-ice --parsable)
export AH_COMMIT="$(git rev-parse HEAD)"  # every job checks it runs this commit (D-AH2)
j1=$(AH_CMD=loop AH_ARGS="--out $R/runs/$SM --split train --arms $ALL --model qwen3-8b --calib $CAL --max-games 2 --k-none 3 --smoke" sbatch "${S[@]}" --time=3:00:00 --job-name=AH-smoke --export=ALL pace/AH_job.sbatch)
j2=$(AH_CMD=loop AH_ARGS="--out $R/runs/${SM}_aa --split train --arms r2_aware,s_aware,r1_aware --model qwen3-8b --calib $CAL --max-games 1 --smoke --no-cache" sbatch "${S[@]}" --time=1:30:00 --job-name=AH-smoke-aa --dependency=afterok:$j1 --export=ALL pace/AH_job.sbatch)
j3=$(AH_CMD=cache-check AH_ARGS="--run $R/runs/$SM --out $R/runs/${SM}_cache_check --calib $CAL --games 1" sbatch "${S[@]}" --dependency=afterok:$j1 --export=ALL pace/AH_cpu.sbatch)
j4=$(AH_CMD=label-check AH_ARGS="--run $R/runs/$SM --out $R/runs/${SM}_label_check.json --max 500" sbatch "${S[@]}" --dependency=afterok:$j1 --export=ALL pace/AH_cpu.sbatch)
j5=$(AH_CMD=smoke-gate AH_ARGS="--run $R/runs/$SM" sbatch "${S[@]}" --dependency=afterok:$j2:$j3:$j4 --export=ALL pace/AH_cpu.sbatch)
j6=$(AH_CMD=aa-check AH_ARGS="--run $R/runs/$SM --aa $R/runs/${SM}_aa" sbatch "${S[@]}" --dependency=afterok:$j2 --export=ALL pace/AH_cpu.sbatch)
echo "smoke $j1 aa $j2 cache $j3 labels $j4 gate $j5 aa-check $j6" | tee -a "$R/jobs_smoke.txt"
