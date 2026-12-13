#!/bin/bash
# Submit W8e from ICE at its freeze tag (one queue slot), after W8d's prepare (references) and training (7B adapters):
#   RUN_DIR=/storage/ice1/2/1/gmat3/research/W8e/run1 W8D_PREP=<id> W8D_TRAIN=<id> bash code/pace/research/W8e_submit.sh
# Each W8d job still pending or running becomes an afterok dependency; a COMPLETED one is dropped from the dependency
# list but its output must exist (train_gate.json; refs/refs_b2.json); any other state refuses the submission
# (implementation review I2). The job ends by Dec 16 17:00 (--deadline). 3.0 GPU-hours reserved in the ledger first.
set -euo pipefail
cd /storage/ice1/2/1/gmat3/research/W8e
: "${RUN_DIR:?}" "${W8D_PREP:?}" "${W8D_TRAIN:?}"
W8D=/storage/ice1/2/1/gmat3/research/W8d/run1
[[ "${RESUME:-0}" == 1 ]] || test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists: use a new run folder"; exit 1; }
( cd code && test -z "$(git status --porcelain)" && git tag --points-at HEAD | grep '^research-W8e-design-frozen-' >/dev/null ) \
  || { echo "code/ is dirty or not at a W8e freeze tag"; exit 1; }
DEPS=""
for pair in "$W8D_PREP:$W8D/refs/refs_b2.json" "$W8D_TRAIN:$W8D/train_gate.json"; do
  J=${pair%%:*}; F=${pair#*:}
  ST=$(sacct -X -n -P -o State -j "$J" | head -1 | cut -d' ' -f1)
  case "$ST" in
    PENDING|RUNNING|REQUEUED|CONFIGURING) DEPS="$DEPS:$J" ;;
    COMPLETED) test -f "$F" || { echo "job $J completed but $F is missing"; exit 1; } ;;
    *) echo "W8d job $J is in state '$ST': not submitting"; exit 1 ;;
  esac
done
mkdir -p logs "$RUN_DIR"
export RUN_DIR
DEPARG=(); [[ -n "$DEPS" ]] && DEPARG=(--kill-on-invalid-dep=yes "--dependency=afterok${DEPS}")
J=$(STOP_MIN=160 sbatch --parsable -A coc -q coc-ice -p ice-gpu -t 3:00:00 --nice=300 --export=ALL -J W8e-gpu \
    -o "logs/%x_%j.out" ${DEPARG[@]+"${DEPARG[@]}"} --deadline=2026-12-16T17:00:00 code/pace/research/W8e_gpu.sbatch)
echo "W8e $J (dependency: ${DEPS:-none})"
