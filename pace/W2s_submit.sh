#!/usr/bin/env bash
# W2s submission from the ICE login node in the frozen checkout. `check` (CPU data gate), then `chain` (GPU runs job,
# 4:45, then the CPU analysis, afterany). Reserve 4.75 GPU-h in the ledger before `chain`. Records jobs in jobs.txt.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W2s
cd "${ROOT}/code"
git describe --exact-match --tags HEAD | grep -qE '^research-W2s-(design-frozen|deviation)-' || { echo "not at a W2s tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice --nice=300)
sub() { local id; id=$(sbatch --parsable "${COMMON[@]}" "$@"); echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"; echo "${id}"; }
need() { [[ "$1" =~ ^[0-9]+$ ]] || { echo "submission failed; see jobs.txt"; exit 1; }; }
case "${1:?}" in
  check) [[ ! -f "${ROOT}/gates/data_gate.json" ]] || { echo "data gate exists"; exit 1; }
         i=$(sub -p ice-cpu pace/W2s_check.sbatch); need "$i"; echo "$i" ;;
  chain) ! grep -q W2s_runs.sbatch "${ROOT}/jobs.txt" 2>/dev/null || { echo "already submitted"; exit 1; }
         python3 -c 'import json; assert json.load(open("'"${ROOT}"'/gates/data_gate.json"))["pass"] is True' || { echo "data gate not passed"; exit 1; }
         g=$(sub -p ice-gpu -t 4:45:00 pace/W2s_runs.sbatch); need "$g"
         z=$(sub -p ice-cpu --dependency=afterany:"$g" pace/W2s_analysis.sbatch); need "$z"; echo "$g $z" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
