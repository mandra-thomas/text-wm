#!/usr/bin/env bash
# W2 submission from the ICE login node, in the frozen checkout (design section 8). Usage:
#   bash pace/W2_submit.sh check                       # CPU check (data gate), then stop
#   bash pace/W2_submit.sh chain                       # after the data gate: stage 0, screening, anchor, E1, analysis
# Records every job id, command, tag and commit in $W2_ROOT/jobs.txt. The ledger reservation (the sum of
# the hours in pace/W2_jobs.json) is made from the laptop BEFORE this script is run.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W2
cd "${ROOT}/code"
git describe --exact-match --tags HEAD | grep -qE '^research-W2-(design-frozen|deviation)-' || { echo "not at a frozen tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice --nice=300)
log() { echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) $*" | tee -a "${ROOT}/jobs.txt"; }
sub() { local id; id=$(sbatch --parsable "${COMMON[@]}" "$@"); log "${id} JOB=${JOB:-} GATES=${GATES:-} EXPAND=${EXPAND:-} sbatch ${COMMON[*]} $*"; echo "${id}"; }
hours() { python3 -c 'import json,sys; print(json.load(open("pace/W2_jobs.json"))[sys.argv[1]]["hours"])' "$1"; }
hms() { python3 -c 'import sys; h=float(sys.argv[1]); m=int(round(h*60)); print(f"{m//60}:{m%60:02d}:00")' "$1"; }
case "${1:?}" in
  check)
    [[ ! -f "${ROOT}/gates/data_gate.json" ]] || { echo "data gate exists"; exit 1; }
    sub -p ice-cpu pace/W2_check.sbatch ;;
  chain)
    python3 -c 'import json; assert json.load(open("'"${ROOT}"'/gates/data_gate.json"))["pass"] is True' || { echo "data gate not passed"; exit 1; }
    ! grep -q W2_stage0.sbatch "${ROOT}/jobs.txt" 2>/dev/null || { echo "the chain was already submitted (jobs.txt)"; exit 1; }
    # afterany everywhere: every job checks its gates itself and exits without work, so nothing can hang on a
    # dependency that can no longer be met
    need() { [[ "$1" =~ ^[0-9]+$ ]] || { echo "submission failed; see ${ROOT}/jobs.txt for what was submitted"; exit 1; }; }
    s0=$(sub -p ice-gpu -t "$(hms "$(hours stage0)")" pace/W2_stage0.sbatch | tail -1); need "${s0}"
    a=$(JOB=screenA sub --export=ALL -p ice-gpu -t "$(hms "$(hours screenA)")" --dependency=afterany:"${s0}" --job-name=W2-screenA pace/W2_runs.sbatch | tail -1); need "${a}"
    b=$(JOB=screenB sub --export=ALL -p ice-gpu -t "$(hms "$(hours screenB)")" --dependency=afterany:"${s0}" --job-name=W2-screenB pace/W2_runs.sbatch | tail -1); need "${b}"
    an=$(JOB=anchor GATES="data smoke" sub --export=ALL -p ice-gpu -t "$(hms "$(hours anchor)")" --dependency=afterany:"${s0}" --job-name=W2-anchor pace/W2_runs.sbatch | tail -1); need "${an}"
    e=$(JOB=E1 EXPAND=1 sub --export=ALL -p ice-gpu -t "$(hms "$(hours E1)")" --dependency=afterany:"${a}":"${b}" --job-name=W2-E1 pace/W2_runs.sbatch | tail -1); need "${e}"
    z=$(sub -p ice-cpu --dependency=afterany:"${e}":"${an}" pace/W2_analysis.sbatch | tail -1); need "${z}" ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
