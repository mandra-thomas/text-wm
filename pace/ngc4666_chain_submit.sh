#!/usr/bin/env bash
# NGC4666 job chain hook (design EXP2 section 7; review M1). Called by pace/_ngc4666.sh at the end of every job that
# the chain submitted (NGC_CHAIN_PHASE set), as
#   bash pace/ngc4666_chain_submit.sh after --exit <runner exit code>
# It runs `python -m wf.research.ngc.chain` from the checkout the job ran in, which reads the status files under
# NGC_OUT and submits the next step (or the same step after a clean stop before the wall time), or writes
# "not run (budget)" markers, or stops. The decision rules are in wf/research/ngc/chain.py; the runbook explains them.
# Python: NGC_PYTHON if set, otherwise `python` on PATH (inside a job, the serve2 environment is already active).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${NGC_OUT:?set NGC_OUT}"
: "${NGC_PARAMS:?set NGC_PARAMS}"
exec "${NGC_PYTHON:-python}" -m wf.research.ngc.chain "$@"
