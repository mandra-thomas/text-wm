#!/usr/bin/env bash
# W2s2 submission from the ICE login node in the frozen checkout, by the coordinator after owner approval.
#   W2S2_PLAN=full pace/W2s2_submit.sh check     # CPU data gate (alone)
#   W2S2_PLAN=full pace/W2s2_submit.sh chain     # calibration (GPU, 0:20) -> main runs (GPU, afterany) -> analysis (CPU, afterany)
# Reserve in the ledger first: minimal 0.33 + 2.00 = 2.33 GPU-h; full 0.33 + 3.00 = 3.33 GPU-h.
# Every job carries --deadline (all W2s2 jobs end by 2026-12-16 17:00 EST). Records every submission in jobs.txt.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W2s2
cd "${ROOT}/code"
git describe --exact-match --tags HEAD | grep -qE '^research-W2s2-(design-frozen|deviation)-' || { echo "not at a W2s2 tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
PLAN="${W2S2_PLAN:?set W2S2_PLAN=minimal or full}"
case "${PLAN}" in minimal) T_RUNS=2:00:00; LIMIT_S=7200 ;; full) T_RUNS=3:00:00; LIMIT_S=10800 ;; *) echo "bad plan"; exit 1 ;; esac
NICE="${W2S2_NICE:?set W2S2_NICE to the value the coordinator assigns}"
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T17:00:00)
sub() { local id; id=$(W2S2_PLAN="${PLAN}" W2S2_LIMIT_S="${LIMIT_S}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@"); echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) plan=${PLAN} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"; echo "${id}"; }
need() { [[ "$1" =~ ^[0-9]+$ ]] || { echo "submission failed; see jobs.txt"; exit 1; }; }
case "${1:?}" in
  check) [[ ! -f "${ROOT}/gates/data_gate.json" ]] || { echo "data gate exists"; exit 1; }
         i=$(sub -p ice-cpu pace/W2s2_check.sbatch); need "$i"; echo "$i" ;;
  chain) ! grep -q W2s2_calib.sbatch "${ROOT}/jobs.txt" 2>/dev/null || { echo "already submitted"; exit 1; }
         python3 -c 'import json; assert json.load(open("'"${ROOT}"'/gates/data_gate.json"))["pass"] is True' || { echo "data gate not passed"; exit 1; }
         c=$(sub -p ice-gpu -t 0:20:00 pace/W2s2_calib.sbatch); need "$c"
         g=$(sub -p ice-gpu -t "${T_RUNS}" --dependency=afterany:"$c" pace/W2s2_runs.sbatch); need "$g"
         z=$(sub -p ice-cpu --dependency=afterany:"$g" pace/W2s2_analysis.sbatch); need "$z"; echo "$c $g $z" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
