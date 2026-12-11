#!/bin/bash
# FM chain (notes/research/FM_design.md section 10). Run on ICE from /storage/ice1/2/1/gmat3/research/FM/code at the
# freeze tag, AFTER reserving the worst case in the shared ledger (sum of the GPU limits in design.JOBS).
#   smoke (GPU, runs the gate) -> main1, main2 (GPU, stage 1) -> analyse1 (CPU; expansion rule)
#     -> expand (GPU, stage 2) -> analyse2 (CPU)
# Six jobs queued at most. Writes analysis/chain.json with every job id (analyse1 reads it to cancel the expansion).
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
mkdir -p "${FM_ROOT}/logs" "${FM_ROOT}/analysis"
lim() { python3 -c "from wf.research.fm.design import JOBS; m=JOBS['$1']['limit_min']; print(f'{m // 60}:{m % 60:02d}:00')"; }
mods() { python3 -c "from wf.research.fm.design import JOBS; print(':'.join(JOBS['$1']['models']))"; }
G="-A coc -q coc-ice -p ice-gpu --nice=900"
C="-A coc -p ice-cpu --nice=900"
L="${FM_ROOT}/logs"
SM=$(FM_STAGE=smoke FM_MODELS=$(mods smoke) sbatch --parsable --export=ALL ${G} -t "$(lim smoke)" -J FM-smoke \
  -o "${L}/FM-smoke_%j.out" -e "${L}/FM-smoke_%j.err" pace/fm_gpu.sbatch)
M1=$(FM_STAGE=1 FM_MODELS=$(mods main1) sbatch --parsable --export=ALL ${G} -t "$(lim main1)" -J FM-main1 \
  --dependency=afterok:${SM} -o "${L}/FM-main1_%j.out" -e "${L}/FM-main1_%j.err" pace/fm_gpu.sbatch)
M2=$(FM_STAGE=1 FM_MODELS=$(mods main2) sbatch --parsable --export=ALL ${G} -t "$(lim main2)" -J FM-main2 \
  --dependency=afterok:${SM} -o "${L}/FM-main2_%j.out" -e "${L}/FM-main2_%j.err" pace/fm_gpu.sbatch)
A1=$(FM_STAGE=1 sbatch --parsable --export=ALL ${C} -t 1:00:00 -J FM-analyse1 --dependency=afterok:${M1}:${M2} \
  -o "${L}/FM-analyse1_%j.out" -e "${L}/FM-analyse1_%j.err" pace/fm_cpu.sbatch)
EX=$(FM_STAGE=2 FM_MODELS=$(mods expand) sbatch --parsable --export=ALL ${G} -t "$(lim expand)" -J FM-expand \
  --dependency=afterok:${A1} -o "${L}/FM-expand_%j.out" -e "${L}/FM-expand_%j.err" pace/fm_gpu.sbatch)
A2=$(FM_STAGE=2 sbatch --parsable --export=ALL ${C} -t 1:00:00 -J FM-analyse2 --dependency=afterok:${EX} \
  -o "${L}/FM-analyse2_%j.out" -e "${L}/FM-analyse2_%j.err" pace/fm_cpu.sbatch)
python3 - "${FM_ROOT}/analysis/chain.json" <<PY
import json, sys
json.dump({"smoke": "${SM}", "main1": "${M1}", "main2": "${M2}", "analyse1": "${A1}", "expand": "${EX}",
           "analyse2": "${A2}", "commit": "$(git rev-parse HEAD)"}, open(sys.argv[1], "w"), indent=1)
PY
cat "${FM_ROOT}/analysis/chain.json"
