#!/usr/bin/env bash
# Review check c6: ESv2_submit.sh passes job variables as temporary assignments in front of the shell function sub
# (e.g. STAGE=pilot sub smoke-prep ...), and sub runs `env -u ... sbatch --export=ALL`. Do such assignments reach a
# child process started inside the function, also inside $( )? (bash, set -euo pipefail as in the helper)
set -euo pipefail
sub() { local st=$1; shift; env -u PYTHONPATH sh -c 'echo "child sees STAGE=${STAGE:-<unset>} VERSION=${VERSION:-<unset>} SHARD=${SHARD:-<unset>} FINAL=${FINAL:-<unset>}"'; }
x=$(STAGE=pilot sub smoke-prep); echo "$x"
y=$(VERSION=minimal SHARD=0 SHARDS=3 sub main-0); echo "$y"
z=$(FINAL=0 sub gateE); echo "$z"
echo "after the calls, STAGE in the helper's shell: ${STAGE:-<unset>}"
