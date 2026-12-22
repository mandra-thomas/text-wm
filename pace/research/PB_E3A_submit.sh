#!/bin/bash
# Submit PB-E3A's three GPU jobs (notes/research/PB_E3A_design.md, section 9). Run on the cluster only after the design
# is reviewed and frozen by tag, the execution checkouts exist, and the ledger reservation is made. Without --submit it
# prints the commands only. Variables go before sbatch (never in --export, which cuts at commas).
#   bash pace/research/PB_E3A_submit.sh <E3A_TAG> [--submit]
set -euo pipefail
TAG=${1:?freeze tag}; GO=${2:-}
R=/storage/ice1/2/1/gmat3/research/PB_E3A
EXEC=$R/exec/$TAG
[[ "$GO" == --submit ]] || { for J in 1 2 3; do echo "E3A_JOB=$J E3A_TAG=$TAG sbatch --job-name=PB-E3A-runs-$J $EXEC/pace/research/PB_E3A_runs.sbatch"; done; exit 0; }
test -d "$EXEC" && test -d "$R/b2code" || { echo "execution checkouts missing"; exit 3; }
mkdir -p "$R/logs"
for J in 1 2 3; do
  E3A_JOB=$J E3A_TAG=$TAG sbatch --parsable --job-name=PB-E3A-runs-$J "$EXEC/pace/research/PB_E3A_runs.sbatch"
done
