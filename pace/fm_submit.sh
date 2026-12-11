#!/bin/bash
# FM chain (notes/research/FM_design.md section 10). Run on ICE from /storage/ice1/2/1/gmat3/research/FM/code at the
# freeze tag, AFTER reserving the worst case in the shared ledger (sum of the GPU limits in design.JOBS).
#   smoke (GPU, runs the gate) -afterok-> main1, main2 (GPU, stage 1) -afterany-> analyse1 (CPU; expansion rule)
#     -afterok-> expand (GPU, stage 2) -afterany-> analyse2 (CPU)
# Six jobs. --kill-on-invalid-dep=yes: a dependent whose condition can no longer hold is cancelled, not left queued.
# analysis/chain.txt gets one "name jobid" line per job as it is submitted. Refuses to run twice.
set -euo pipefail
FM_ROOT=/storage/ice1/2/1/gmat3/research/FM
cd "${FM_ROOT}/code"
git describe --tags --match 'research-FM-design-frozen-*' --exact-match HEAD
mkdir -p "${FM_ROOT}/logs" "${FM_ROOT}/analysis"
CHAIN="${FM_ROOT}/analysis/chain.txt"
[[ ! -e "${CHAIN}" ]] || { echo "${CHAIN} exists: the chain was already submitted; refused"; exit 1; }
job() { python3 -c "
from wf.research.fm.design import JOBS
j = JOBS['$1']; m = j['limit_min']
print(':'.join(j['models']) if '$2' == 'models' else f'{m // 60}:{m % 60:02d}:00')"; }
L="${FM_ROOT}/logs"
sub() { # name script env-stage env-models time partition dependency
  local id
  id=$(FM_STAGE="$3" FM_MODELS="$4" sbatch --parsable --export=ALL -A coc -q coc-ice -p "$6" --nice=900 -t "$5" -J "FM-$1" \
    --kill-on-invalid-dep=yes ${7:+--dependency=$7} -o "${L}/FM-$1_%j.out" -e "${L}/FM-$1_%j.err" "$2") \
    || { echo "submit failed: $1; jobs submitted so far are in ${CHAIN}" >&2; exit 1; }
  [[ "${id}" =~ ^[0-9]+$ ]] || { echo "submit of $1 returned no job id: '${id}'" >&2; exit 1; }
  echo "$1 ${id}" >> "${CHAIN}"
  echo "${id}"
}
SM=$(sub smoke pace/fm_gpu.sbatch smoke "$(job smoke models)" "$(job smoke time)" ice-gpu "")
M1=$(sub main1 pace/fm_gpu.sbatch 1 "$(job main1 models)" "$(job main1 time)" ice-gpu "afterok:${SM}")
M2=$(sub main2 pace/fm_gpu.sbatch 1 "$(job main2 models)" "$(job main2 time)" ice-gpu "afterok:${SM}")
A1=$(sub analyse1 pace/fm_cpu.sbatch 1 none 1:00:00 ice-cpu "afterany:${M1}:${M2}")
EX=$(sub expand pace/fm_gpu.sbatch 2 "$(job expand models)" "$(job expand time)" ice-gpu "afterok:${A1}")
A2=$(sub analyse2 pace/fm_cpu.sbatch 2 none 1:00:00 ice-cpu "afterany:${EX}")
cat "${CHAIN}"
