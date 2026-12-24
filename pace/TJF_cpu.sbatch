#!/bin/bash
#SBATCH --job-name=TJF-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0,atl1-1-02-003-31-0
#SBATCH --output=logs/TJF_cpu_%j.out
#SBATCH --error=logs/TJF_cpu_%j.err
#
# TJF CPU jobs, submitted by pace/TJF_submit.sh only (environment as pace/TJF_gpu.sbatch; no cluster path here):
#   TJF_STAGE=g4             G4 of TJF_POP from the parser and whichever readers exist -> scores/g4_<pop>.json
#                            (python -m wf.research.tjf.run --stage g4; the --model argument is unused by this stage)
#   TJF_STAGE=agent-readout  A.2 readout of agents/<TJF_AGENT_SET> -> agents/readout_<set>.json; for the pilot also the
#                            A.3 blind rule -> agents/rule_pilot.json (the smoke readout reads only the games played)
set -euo pipefail
ROOT="${TJF_ROOT:?}"; CODE="${TJF_CODE:?}"; STAGE="${TJF_STAGE:?}"; SERVE="${TJF_SERVE_ENV:?}"
POP="${TJF_POP:-A}"
cd "${CODE}"
PY="${SERVE}/bin/python"
pyc() { PYTHONPATH="${CODE}" "${PY}" "$@"; }
TAGRE="$(pyc -c 'from wf.research.tjf import params as PR; print(PR.RUN_TAG_RE)')"
TAGPFX="$(pyc -c 'from wf.research.tjf import params as PR; print(PR.TAG_PREFIX)')"
git tag --points-at HEAD | grep -qE "${TAGRE}" || { echo "HEAD is not at a TJF params or deviation tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
for kind in design-frozen params; do
  ok=0
  for t in $(git tag -l "${TAGPFX}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
  [[ "${ok}" == 1 ]] || { echo "no TJF ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
done
echo "=== TJF ${STAGE} START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) ==="
case "${STAGE}" in
  g4)
    pyc -m wf.research.tjf.run --model "$(pyc -c 'from wf.research.tjf import params as PR; print(PR.READER)')" \
      --stage g4 --data "${TJF_DATA:?}" --root "${ROOT}/scores" --pop "${POP}" --code "${CODE}" ;;
  agent-readout)
    SET="${TJF_AGENT_SET:?}"
    GARG=()
    [[ "${SET}" == pilot ]] && GARG=(--games "${TJF_GAMES:?}")
    pyc -m wf.research.tjf.agent readout --root "${ROOT}/agents/${SET}" ${GARG[@]+"${GARG[@]}"} \
      --out "${ROOT}/agents/readout_${SET}.json"
    if [[ "${SET}" == pilot ]]; then
      pyc -m wf.research.tjf.agent rule --readout "${ROOT}/agents/readout_pilot.json" --out "${ROOT}/agents/rule_pilot.json"
    fi ;;
  *) echo "unknown CPU stage ${STAGE}"; exit 2 ;;
esac
echo "=== TJF ${STAGE} END $(date) ==="
