#!/bin/bash
# For the coordinator only, after the pilot's gate: submit the main run at a released size (design section 8).
#   pace/research/syn_submit_main.sh main|minimal
# Refuses unless gates/gate.json says pass true. Each model's -t is the gate's pre-specified time limit for that size
# (release_cost); the reservation to record in the ledger BEFORE running this is printed by --dry-run:
#   pace/research/syn_submit_main.sh main --dry-run
# One model only (the single permitted retry, or a partial release), with the analysis after it:
#   pace/research/syn_submit_main.sh main --model qwen3-8b
# Four GPU jobs (one per model, independent) and the analysis on CPU after all four (afterany).
set -euo pipefail
V=${1:?main or minimal}
R=/storage/ice1/2/1/gmat3/research/SYN
cd "${R}/code"
mkdir -p "${R}/logs"
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct
LIMITS=$("${PY}" - "${R}/gates/gate.json" "${V}" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
if g.get("pass") is not True:
    sys.exit("gate did not pass: the main run is not released")
c = g["release_cost"][sys.argv[2]]
print(" ".join(f"{k}={v['time_limit_minutes']}" for k, v in c["per_model"].items()))
print(f"# reservation {c['reservation_gpu_hours']:.2f} GPU-h, projected {c['projected_gpu_hours']:.2f}", file=sys.stderr)
PY
)
echo "limits (minutes): ${LIMITS}"
[[ "${2:-}" == "--dry-run" ]] && exit 0
MAIN=()
ONLY=""
[[ "${2:-}" == "--model" ]] && ONLY=${3:?model}
for kv in ${LIMITS}; do
  m=${kv%%=*}; t=${kv##*=}
  [[ -z "${ONLY}" || "${ONLY}" == "${m}" ]] || continue
  j=$(SYN_MODE=main SYN_MODEL=${m} SYN_VERSION=${V} sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-gpu \
      -t "${t}" -J "SYN-${V}-${m}" pace/research/syn_gpu.sbatch)
  echo "${V} ${m} ${j} -t ${t}min"
  MAIN+=("${j}")
done
[[ ${#MAIN[@]} -gt 0 ]] || { echo "no model matches '${ONLY}'"; exit 2; }
DEP=$(IFS=:; echo "${MAIN[*]}")
A=$(SYN_VERSION=${V} SYN_MODELS=${MODELS} sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-cpu -t 1:00:00 \
    -J SYN-analysis --dependency=afterany:${DEP} pace/research/syn_cpu.sbatch)
echo "analysis ${A}"
