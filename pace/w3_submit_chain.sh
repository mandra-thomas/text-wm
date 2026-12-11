#!/bin/bash
# Submits the whole W3 chain on ICE: smoke -> gate -> main a, main b -> analysis (W3_oracle_info_design.md, section 9).
# Run on the ICE login node from /storage/ice1/2/1/gmat3/research/W3/code at the freeze tag:
#   bash pace/w3_submit_chain.sh            (add --test-only as $1 for sbatch's own check, which submits nothing)
# Reserve SMOKE_MIN + A_MIN + B_MIN minutes of one GPU in the shared ledger first.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/W3
SMOKE_MIN=20 A_MIN=96 B_MIN=48 LIMIT=6
cd "${R}/code"
TAG=$(git describe --tags --exact-match --match 'research-W3-design-frozen-*' HEAD)
[[ -z "$(git status --porcelain)" ]] || { echo "checkout not clean"; exit 2; }
mkdir -p "${R}/logs"
for d in smoke gates runs analysis; do
  [[ ! -e "${R}/${d}" ]] || { echo "${R}/${d} exists: move it aside first"; exit 2; }
done
GPU=(-A coc -q coc-ice -p ice-gpu --nice=300 --export=ALL)
CPU=(-A coc -q coc-ice -p ice-cpu --nice=300 --export=ALL)
if [[ "${1:-}" == "--test-only" ]]; then
  W3_MODE=smoke sbatch --test-only "${GPU[@]}" -t ${A_MIN} pace/w3_gpu.sbatch
  W3_MODE=gate sbatch --test-only "${CPU[@]}" -t 20 pace/w3_cpu.sbatch
  exit 0
fi
WA=$(python3 -c "print(${A_MIN}/60)") WB=$(python3 -c "print(${B_MIN}/60)")
A_MODELS=qwen3-8b:olmo2-7b-instruct B_MODELS=llama3.1-8b:mistral-7b-v0.3
smoke=$(W3_MODE=smoke W3_LIMIT=${LIMIT} W3_MODELS=${A_MODELS}:${B_MODELS} sbatch --parsable "${GPU[@]}" -t ${SMOKE_MIN} -J W3-smoke pace/w3_gpu.sbatch)
# afterany: a secondary model's smoke failure must not stop the gate from judging the primary models
gate=$(W3_MODE=gate W3_LIMIT=${LIMIT} W3_WALL_A=${WA} W3_WALL_B=${WB} sbatch --parsable "${CPU[@]}" -t 20 -J W3-gate -d afterany:${smoke} pace/w3_cpu.sbatch)
a=$(W3_MODE=main W3_JOB=a W3_MODELS=${A_MODELS} sbatch --parsable "${GPU[@]}" -t ${A_MIN} -J W3-main-a -d afterok:${gate} --kill-on-invalid-dep=yes pace/w3_gpu.sbatch)
b=$(W3_MODE=main W3_JOB=b W3_MODELS=${B_MODELS} sbatch --parsable "${GPU[@]}" -t ${B_MIN} -J W3-main-b -d afterok:${gate} --kill-on-invalid-dep=yes pace/w3_gpu.sbatch)
an=$(W3_MODE=analysis sbatch --parsable "${CPU[@]}" -t 90 -J W3-analysis -d afterany:${a}:${b} pace/w3_cpu.sbatch)
echo "tag=${TAG} commit=$(git rev-parse HEAD) smoke=${smoke} gate=${gate} main_a=${a} main_b=${b} analysis=${an}" | tee -a "${R}/logs/submitted.txt"
