#!/bin/bash
# Submit PB-E3A's three GPU jobs (notes/research/PB_E3A_design.md, section 9). Run on the cluster only after the design
# is reviewed and frozen by tag and the execution checkouts exist. Variables go before sbatch (never in --export, which
# cuts at commas). The sequence is:
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG>              # dry run: prints the commands only
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> --submit     # submits the three jobs HELD and prints their IDs
#   (the sprint lead makes the ledger reservation with those job IDs)
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> --release ID1 ID2 ID3   # releases the held jobs
# One job resubmitted (design section 8: once per job, infrastructure failure only, before any reading), with the same
# name, constraint and time limit as at first submission, held, then released after its ledger reservation:
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> --submit --only J        # J = 1, 2 or 3
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> --release ID
# Job 1 runs the reproduction anchor and must run on an H100: it gets --constraint=gpu-h100 (overriding the directive)
# and -t 2:15:00 (preflight about 5 CPU-minutes, 25 runs at x1.3 about 103 minutes, one retry). Jobs 2 and 3 keep the
# directives (H100 or H200, 2:00:00). The analysis is not a cluster job: it runs on the laptop on the copied-off data.
set -euo pipefail
TAG=${1:?freeze tag}; MODE=${2:-}
JOBS=(1 2 3)
if [[ "${3:-}" == "--only" ]]; then
  [[ "${4:-}" =~ ^[123]$ && $# -eq 4 ]] || { echo "--only takes one job number, 1, 2 or 3"; exit 3; }
  JOBS=("$4")
fi
R=/storage/ice1/2/1/gmat3/research/PB_E3A
EXEC=$R/exec/$TAG
extra() { [[ "$1" == 1 ]] && echo "--constraint=gpu-h100 -t 2:15:00" || true; }
case "$MODE" in
  "")
    echo "mkdir -p $R/logs $R/locks"
    for J in "${JOBS[@]}"; do
      echo "E3A_JOB=$J E3A_TAG=$TAG sbatch --parsable --hold --job-name=PB-E3A-runs-$J $(extra $J) $EXEC/pace/research/PB_E3A_runs.sbatch"
    done
    echo "# then: ledger reservation with the job IDs; then: bash $0 $TAG --release <the IDs>"
    ;;
  --submit)
    test -d "$EXEC" && test -d "$R/b2code" || { echo "execution checkouts missing"; exit 3; }
    [[ -e "$R/ANALYSED" ]] && { echo "$R/ANALYSED exists: reading has started, no training job may be submitted"; exit 7; }
    for J in "${JOBS[@]}"; do
      [[ -z "$(squeue -u "$USER" -h -n "PB-E3A-runs-$J")" ]] || { echo "PB-E3A-runs-$J is already queued or running"; exit 6; }
    done
    mkdir -p "$R/logs" "$R/locks"
    IDS=()
    for J in "${JOBS[@]}"; do
      # shellcheck disable=SC2046
      IDS+=("$(E3A_JOB=$J E3A_TAG=$TAG sbatch --parsable --hold --job-name=PB-E3A-runs-$J $(extra $J) "$EXEC/pace/research/PB_E3A_runs.sbatch")")
    done
    echo "submitted HELD: ${IDS[*]}"
    echo "next: ledger reservation with --jobs $(IFS=,; echo "${IDS[*]}"); then: bash $0 $TAG --release ${IDS[*]}"
    ;;
  --release)
    shift 2
    [[ $# -ge 1 && $# -le 3 ]] || { echo "give the held job IDs (one to three)"; exit 3; }
    for ID in "$@"; do
      n=$(squeue -h -j "$ID" -o %j)
      [[ "$n" =~ ^PB-E3A-runs-[123]$ ]] || { echo "job $ID is not a queued PB-E3A job ($n)"; exit 3; }
    done
    scontrol release "$@"
    echo "released: $*"
    ;;
  *) echo "unknown mode $MODE"; exit 3 ;;
esac
