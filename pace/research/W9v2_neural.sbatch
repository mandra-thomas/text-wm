#!/bin/bash
#SBATCH --job-name=W9v2
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W9v2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W9v2/logs/%x_%j.err
# W9 v2 neural feedback loop (notes/research/W9v2_design.md, sections 7 and 8). Resources (partition, GPU, CPUs,
# memory, time, array) are given by pace/research/W9v2_submit.sh, not here.
#   W9V2_STAGE=smoke  W9V2_BACKEND=lora|tiny   contrast-blind timing smoke: call 1 (one round per smoke line), call 2
#                                             (resume and finish), then gates/smoke_<backend>.json. Nothing else.
#   W9V2_STAGE=main   W9V2_BACKEND=lora|tiny  W9V2_PLAN=<plan file>: needs gates/smoke_<backend>.json with pass true.
#                                             With a job array, task i runs only line i of the plan (--only).
#   W9V2_STAGE=pack   W9V2_BACKEND=tiny  W9V2_PLAN, W9V2_PACK_INDEX=i, W9V2_PACK_COUNT=n (deviation D1): plan lines
#                                             i, i+n, i+2n, ... in one job, W9V2_PAR at a time (default 12), each a
#                                             separate process with --only (resumable per round, atomic round dirs),
#                                             threads = cpus / W9V2_PAR; one log per run under logs/pack_<job>/.
# Exit 1 = infrastructure (no gate written); exit 0 = finished or stopped by a gate or the stop time.
source "${W9V2_CODE:-/storage/ice1/2/1/gmat3/research/W9v2/code}/pace/research/W9v2_env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
B="${W9V2_BACKEND:?}"
case "${B}" in
  lora) DEV=cuda; EXTRA=(--base "${BASE_1B}") ;;
  tiny) if "${PY}" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then DEV=cuda; else DEV=cpu; fi
        export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"; EXTRA=() ;;
  *) echo "bad backend"; exit 1 ;;
esac
RUN=("${PY}" -m wf.research.iterated.neural_run --root "${W9V2_ROOT}/${B}" --backend "${B}" --device "${DEV}"
     --commit "${COMMIT}" --stop-at "${STOP_AT}" "${EXTRA[@]}")
case "${W9V2_STAGE:?}" in
  smoke)
    [[ -f "${W9V2_ROOT}/gates/smoke_${B}.json" ]] && { echo "smoke gate exists; nothing to do"; exit 0; }
    P=pace/research/W9v2_plans/smoke_${B}.jsonl
    rm -rf "${W9V2_ROOT}/${B}/runs/smoke_"* "${W9V2_ROOT}/${B}/gates/smoke_${B}_call"*.json
    "${RUN[@]}" --plan "${P}" --smoke --max-rounds-this-call 1 --smoke-call 1 || { echo "smoke call 1 crashed"; exit 1; }
    "${RUN[@]}" --plan "${P}" --smoke --smoke-call 2 || { echo "smoke call 2 crashed"; exit 1; }
    "${PY}" -m wf.research.iterated.neural_run --root "${W9V2_ROOT}/${B}" --backend "${B}" --finalize-smoke \
      || { echo "smoke gate not computable"; exit 1; }
    cp "${W9V2_ROOT}/${B}/gates/smoke_${B}.json" "${W9V2_ROOT}/gates/smoke_${B}.json"
    gate_pass "${W9V2_ROOT}/gates/smoke_${B}.json" && echo "SMOKE PASS" || echo "SMOKE FAIL" ;;
  main)
    gate_pass "${W9V2_ROOT}/gates/smoke_${B}.json" || { echo "smoke gate not passed; no work"; exit 0; }
    P="${W9V2_PLAN:?}"
    ONLY=()
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      NAME="$("${PY}" -c 'import sys; from wf.research.iterated.neural_run import read_plan; print(read_plan(sys.argv[1])[int(sys.argv[2])]["name"])' "${P}" "${SLURM_ARRAY_TASK_ID}")"
      ONLY=(--only "${NAME}")
    fi
    "${RUN[@]}" --plan "${P}" "${ONLY[@]}" || { echo "runner crashed"; exit 1; } ;;
  pack)
    gate_pass "${W9V2_ROOT}/gates/smoke_${B}.json" || { echo "smoke gate not passed; no work"; exit 0; }
    [[ "${B}" == tiny ]] || { echo "the pack stage is for the tiny backend only"; exit 1; }
    P="${W9V2_PLAN:?}"; I="${W9V2_PACK_INDEX:?}"; N="${W9V2_PACK_COUNT:?}"; PAR="${W9V2_PAR:-12}"
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-24} / PAR )); (( OMP_NUM_THREADS >= 1 )) || OMP_NUM_THREADS=1
    LOGD="${W9V2_ROOT}/logs/pack_${SLURM_JOB_ID:-local}"; mkdir -p "${LOGD}"
    mapfile -t NAMES < <("${PY}" -c 'import sys; from wf.research.iterated.neural_run import read_plan; ls = read_plan(sys.argv[1]); print("\n".join(d["name"] for d in ls[int(sys.argv[2])::int(sys.argv[3])]))' "${P}" "${I}" "${N}")
    echo "pack ${I}/${N}: ${#NAMES[@]} runs, ${PAR} at a time, ${OMP_NUM_THREADS} threads each: ${NAMES[*]}"
    run_one() { "${RUN[@]}" --plan "${P}" --only "$1" > "${LOGD}/$1.log" 2>&1; echo $? > "${LOGD}/$1.rc"; }
    for nm in "${NAMES[@]}"; do
      while (( $(jobs -rp | wc -l) >= PAR )); do wait -n || true; done
      run_one "${nm}" &
    done
    wait
    fail=0
    for nm in "${NAMES[@]}"; do
      rc=$(cat "${LOGD}/${nm}.rc" 2>/dev/null || echo missing)
      [[ "${rc}" == 0 ]] || { echo "run ${nm}: exit ${rc} (see ${LOGD}/${nm}.log)"; fail=1; }
    done
    (( fail == 0 )) || { echo "some runs failed"; exit 1; } ;;
  analyse)
    "${PY}" -m wf.research.iterated.neural_run --root "${W9V2_ROOT}/${B}" --analyse "${W9V2_ROOT}/analysis_${B}" ;;
  *) echo "bad stage"; exit 1 ;;
esac
echo "=== END $(date)"
