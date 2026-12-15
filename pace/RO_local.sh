#!/usr/bin/env bash
# RO without Slurm (post-ICE execution package, RO_design.md §15): any machine with one GPU of 48 GB or more and the
# pinned stack (torch 2.14.1+cu126, transformers 5.23.0, the roster's pinned revisions in an HF cache). Same rules as
# on ICE: the code is an immutable checkout of an RO tag (`git worktree add <dir> <tag>` or a clone at the tag), the
# tree must be clean, and the runner derives the code folder from its own location; outputs go to RO_RUNS.
#   RO_RUNS=/data/RO/runs PY=/path/to/python pace/RO_local.sh smoke
#   RO_RUNS=... PY=... RO_HOURS=6 pace/RO_local.sh main lean2        # models one after another, resumable
#   RO_RUNS=... PY=... pace/RO_local.sh sheet lean2 ; pace/RO_local.sh report lean2   (CPU)
# A second invocation of the same stage resumes from the saved generations and block markers.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TAG=$(git -C "${CODE}" describe --exact-match --tags HEAD 2>/dev/null) || { echo "not exactly at a tag: refused"; exit 1; }
[[ "${TAG}" =~ ^research-RO-(smoke|design-frozen|deviation)- ]] || { echo "tag ${TAG} is not an RO tag: refused"; exit 1; }
[[ -z "$(git -C "${CODE}" status --porcelain)" ]] || { echo "dirty checkout (untracked files included): refused"; exit 1; }
RUNS="${RO_RUNS:?set RO_RUNS}"; PY="${PY:?set PY}"
case "${RUNS}" in "${CODE}"*) echo "RO_RUNS must lie outside the code folder"; exit 1 ;; esac
export PYTHONPATH="${CODE}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v'
mkdir -p "${RUNS}/logs"
STAGE="${1:?stage}"
STOP=$(( $(date +%s) + ${RO_HOURS:-12} * 3600 ))
cd "${CODE}"
echo "=== RO local ${STAGE} tag=${TAG} commit=$(git rev-parse HEAD) $(date) ===" | tee -a "${RUNS}/logs/local.log"
case "${STAGE}" in
  smoke)
    for m in qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct; do
      "${PY}" -m wf.research.ro.smoke run --model "${m}" --out "${RUNS}/smoke/${TAG}/${m}" --stop-at $(( $(date +%s) + 600 ))
    done
    "${PY}" -m wf.research.ro.smoke readout --dir "${RUNS}/smoke/${TAG}" \
      --models qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct --out "${RUNS}/smoke/${TAG}/smoke_gate.json" ;;
  main)
    # RO-D5 (review B1): a design-frozen tag only, a passed smoke gate for this code and a passed smoke certification
    [[ "${TAG}" =~ ^research-RO-design-frozen- ]] || { echo "main needs a research-RO-design-frozen- tag"; exit 1; }
    PLAN="${2:?plan}"
    "${PY}" -m wf.research.ro.preflight --plan "${PLAN}" --gate "${RO_SMOKE_GATE:?set RO_SMOKE_GATE to the smoke_gate.json of the smoke commit}"
    rc=0
    for m in $("${PY}" -c 'import sys; from wf.research.ro import config as C; print(" ".join(C.PLANS[sys.argv[1]]["models"]))' "${PLAN}"); do
      # every model reads the HF cache offline; stronger models' snapshots are fetched and verified beforehand with
      # python -m wf.research.ro.weights --model TAG --cache "$HF_HUB_CACHE" --out RECORD.json
      # a model stopped by the time guard (exit 3) does not stop the loop (review m6); rerun the stage to resume it
      r=0
      "${PY}" -m wf.research.ro.job --model "${m}" --plan "${PLAN}" --run "${RUNS}/main-${PLAN}" --stop-at "${STOP}" \
        > >(tee -a "${RUNS}/logs/local.log") 2>&1 || r=$?
      echo "=== ${m} exit ${r} ===" | tee -a "${RUNS}/logs/local.log"
      (( r == 0 )) || rc=${r}
    done
    exit "${rc}" ;;
  sheet)
    PLAN="${2:?plan}"; R="${RUNS}/main-${PLAN}"
    "${PY}" -m wf.research.ro.certify sheet --runs "${R}"/practice/* "${R}"/eval/* --out "${R}/cert" ;;
  report)
    PLAN="${2:?plan}"; R="${RUNS}/main-${PLAN}"
    [[ -f "${R}/cert/labels.jsonl" ]] && { "${PY}" -m wf.research.ro.certify check --dir "${R}/cert" || true; }
    "${PY}" -m wf.research.ro.analysis report --root "${R}" --plan "${PLAN}" --cert "${R}/cert/cert.json" --out "${R}/analysis" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
