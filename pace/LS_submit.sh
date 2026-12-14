#!/usr/bin/env bash
# LS (Paper A, studies 3 and 5) submission from the ICE login node, in the frozen checkout, by the coordinator after
# owner approval and a ledger reservation. Modelled on pace/W2s2_submit.sh (origin/research/W2s2).
#   LS_PLAN=minimal pace/LS_submit.sh smoke     # contrast-blind timing smoke of the plan's new models (one L40S job,
#                                               # <= 0.3 GPU-h) + readout and cost projection (CPU, afterany)
#   LS_PLAN=minimal pace/LS_submit.sh chain     # one GPU job per model of the plan, in parallel; analysis (CPU) afterany
#   LS_PLAN=minimal pace/LS_submit.sh resubmit  # the ONE resubmission of the chain's unfinished models (resumes)
#   LS_PLAN=preferred LS_MODELS=a:b:c [LS_AFTER=id:id] [LS_THINK_EXTRA=1] [LS_NO_SMOKE=1] pace/LS_submit.sh add
#       (LS-D2: may be repeated for models not yet run, while the plan's analysis has written no metrics.json; give
#       every still-queued LS model job and earlier analysis job of the plan in LS_AFTER)
#       deviation LS-D1 (2026-12-14, design note section 14): GPU jobs for the named models only (never one that is
#       complete or has a queued or running LS job), then the plan's analysis afterany on them and on LS_AFTER (the
#       running jobs of models scored earlier), so the analysis reads every model of the plan; analysis definitions
#       unchanged. LS_THINK_EXTRA=1 adds the reasoning condition for Qwen3.8-27B as a descriptive extra (its own job
#       afterany the model's main job, and a CPU report), outside the frozen readings. LS_NO_SMOKE=1 lets models of
#       the plan's smoke list run unsmoked (their jobs still run the tokenization gate first); it is logged.
# Plans (wf/research/ls/frozen.py): minimal = Qwen3-8B and Llama-3.1-8B, 96 evaluation items; preferred = all 7 models,
# 96 items; expanded = all 7, 128 items, plus Qwen3.8-27B with thinking on. Reserve the plan's projected GPU-hours
# (smoke/readout.json, "cost") in the ledger first.
# Every job: -A coc -q coc-ice, --nice (LS_NICE, default 0), --deadline=2026-12-16T21:00:00; the environment is rebuilt
# explicitly (env -u ... ; only LS_* variables pass), so development settings in the login shell never reach a job.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/LS
CODE="${ROOT}/code"
cd "${CODE}"
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-legit-semantic-(frozen|deviation)-' \
  || { echo "not at an LS freeze or deviation tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
NICE="${LS_NICE:-0}"
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00 "--chdir=${ROOT}")
SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python

sub() {  # <plan> <model-or-models> <stage> sbatch-args... ; prints the job id; logs only a successful submission
  local plan="$1" model="$2" stage="$3" id
  shift 3
  # sbatch --export=ALL,VAR=a,b would cut a value at a comma: every variable is set in the environment instead
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       LS_ROOT="${ROOT}" LS_CODE="${CODE}" LS_PLAN="${plan}" LS_MODEL="${model}" LS_STAGE="${stage}" \
       LS_SMOKE_READOUT="${LS_SMOKE_READOUT_SUB:-}" LS_FINAL="${LS_FINAL_SUB:-}" \
       LS_THINK_EXTRA="${LS_THINK_EXTRA_SUB:-}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) plan=${plan} ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

BIG_CONSTRAINT="${LS_BIG_CONSTRAINT:-gpu-h100}"   # LS-D1: 27B/31B on one H100 80 GB (ice-gpu); A100-80GB was the default
resources() {  # <model> <plan> <stage: main|think> -> sbatch resource arguments
  # Time limits: 1.5 x the upper projection at the program's measured rates (smoke.project; review finding 5); GPU
  # time is charged as used, the limit only bounds a stuck job. Large models get one card of 80 GB.
  "${SERVE2}" - "$1" "$2" "$3" "${ROOT}/smoke/readout.json" "${BIG_CONSTRAINT}" <<'PY'
import json, math, sys
from pathlib import Path
sys.path.insert(0, ".")
from wf.research.ls import smoke
from wf.research.ls.models import ROSTER
tag, plan, stage, ro = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
m = ROSTER[tag]
readout = json.loads(ro.read_text())["readout"] if ro.exists() else {}
hi = smoke.project(readout)["plans"][plan]["per_model"][tag]["gpu_h_high"]
if stage == "think":
    hi = smoke.THINK_PROMPTS * smoke.THINK_TOKENS / smoke.THINK_TOK_PER_S / 3600 + 1.0
minutes = max(60, math.ceil(1.5 * hi * 60 / 15) * 15)
gpu = sys.argv[5] if m.gpu_min_gb >= 80 else m.gpu
print(f"-p coc-gpu,ice-gpu --gres=gpu:1 --constraint={gpu} --mem={m.mem_gb}G -t {minutes // 60}:{minutes % 60:02d}:00")
PY
}

materialize() { PYTHONPATH="${CODE}" "${SERVE2}" -m wf.research.ls.frozen --materialize "${ROOT}/items"; }

n_stage() { if [[ -f "${ROOT}/jobs.txt" ]]; then grep -c "stage=$1 " "${ROOT}/jobs.txt" || true; else echo 0; fi; }

active() {  # LS job ids from jobs.txt still queued or running
  local ids q
  ids=$(grep -oE 'plan=[a-z]+ [0-9]+ ' "${ROOT}/jobs.txt" 2>/dev/null | awk '{print $2}' | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

chain() {  # <plan> <models...>: one GPU job per model (parallel), then the analysis afterany; a partial chain is cancelled
  local plan="$1" ids=() id m
  shift
  for m in "$@"; do
    # shellcheck disable=SC2046
    if ! id=$(sub "${plan}" "${m}" "main_${plan}" $(resources "${m}" "${plan}" main) "${CODE}/pace/LS_gpu.sbatch"); then
      [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"
      echo "submission for ${m} failed; cancelled ${ids[*]:-nothing}"; exit 1
    fi
    ids+=("${id}")
    if [[ "$(PYTHONPATH="${CODE}" "${SERVE2}" -c "from wf.research.ls.frozen import PLANS; from wf.research.ls.models import THINK_MODELS; print(int(PLANS['${plan}']['think'] and '${m}' in THINK_MODELS))")" == 1 ]]; then
      # shellcheck disable=SC2046
      if ! id=$(sub "${plan}" "${m}" "think_${plan}" $(resources "${m}" "${plan}" think) --dependency=afterany:"${id}" \
                "${CODE}/pace/LS_gpu.sbatch"); then
        scancel "${ids[@]}"; echo "reasoning-condition submission for ${m} failed; cancelled ${ids[*]}"; exit 1
      fi
      ids+=("${id}")
    fi
  done
  local dep
  dep=$(IFS=:; echo "${ids[*]}${LS_AFTER:+:${LS_AFTER}}")
  if ! id=$(LS_FINAL_SUB="${LS_FINAL_SUB:-}" sub "${plan}" all "analysis_${plan}" -p ice-cpu --dependency=afterany:"${dep}" "${CODE}/pace/LS_analysis.sbatch"); then
    scancel "${ids[@]}"; echo "analysis submission failed; cancelled ${ids[*]}"; exit 1
  fi
  echo "${ids[*]} ${id}"
}

todo() {  # <plan>: the plan's models whose stages are not all finished (practice, gate, evaluation, reasoning)
  PYTHONPATH="${CODE}" "${SERVE2}" - "${ROOT}" "$1" <<'PY'
import json, sys
from pathlib import Path
from wf.research.ls.frozen import PLANS
from wf.research.ls.models import THINK_MODELS
root, plan = Path(sys.argv[1]), PLANS[sys.argv[2]]
for m in plan["models"]:
    g = root / "gates" / f"{m}.json"
    if not (root / "practice" / m / "DONE.json").exists() or not g.exists():
        print(m); continue
    if not json.loads(g.read_text())["evaluate"]:
        continue
    done = root / "evaluation" / m / "DONE.json"
    if not done.exists() or len(json.loads(done.read_text())["items"]) < plan["n_eval"]:
        print(m); continue
    if plan["think"] and m in THINK_MODELS and not (root / "think" / m / "DONE.json").exists():
        print(m)
PY
}

case "${1:?stage: smoke | chain | resubmit}" in
  smoke)
    PLAN="${LS_PLAN:?set LS_PLAN=minimal, preferred or expanded}"
    [[ "$(n_stage "smoke_${PLAN}")" == 0 ]] || { echo "smoke of plan ${PLAN} already submitted"; exit 1; }
    SM=$(PYTHONPATH="${CODE}" "${SERVE2}" -c "from wf.research.ls.frozen import SMOKE_MODELS; print(':'.join(SMOKE_MODELS['${PLAN}']))")
    [[ -n "${SM}" ]] || { echo "plan ${PLAN} has no new model to smoke"; exit 0; }
    materialize
    s=$(sub "${PLAN}" "${SM}" "smoke_${PLAN}" -p coc-gpu,ice-gpu --gres=gpu:1 --constraint=gpu-l40s --mem=96G \
        -t 0:18:00 "${CODE}/pace/LS_gpu.sbatch") || { echo "smoke submission failed"; exit 1; }
    r=$(LS_SMOKE_READOUT_SUB=1 sub "${PLAN}" "${SM}" "readout_${PLAN}" -p ice-cpu --dependency=afterany:"${s}" \
        "${CODE}/pace/LS_analysis.sbatch") \
      || { scancel "${s}"; echo "readout submission failed; smoke ${s} cancelled"; exit 1; }
    echo "${s} ${r}" ;;
  chain)
    PLAN="${LS_PLAN:?set LS_PLAN=minimal, preferred or expanded}"
    [[ "$(n_stage "analysis_${PLAN}")" == 0 ]] || { echo "chain of plan ${PLAN} already submitted"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "earlier LS jobs still queued or running: ${a}"; exit 1; }
    [[ -f "${ROOT}/smoke/readout.json" ]] || { echo "no smoke readout: run the smoke first"; exit 1; }
    "${SERVE2}" - "${ROOT}/smoke/readout.json" "${PLAN}" <<'PY' || { echo "smoke readout not clean for this plan (tokenization or completion)"; exit 1; }
import json, sys
sys.path.insert(0, ".")
from wf.research.ls.frozen import SMOKE_MODELS
r = json.load(open(sys.argv[1]))["readout"]
order = ["minimal", "preferred", "expanded"]
need = [m for p, ms in SMOKE_MODELS.items() for m in ms if order.index(p) <= order.index(sys.argv[2])]
bad = [m for m in need if r.get(m, {}).get("status") != "smoked" or not r[m].get("tokenization_ok")]
sys.exit(1 if bad else 0)
PY
    materialize
    mapfile -t TODO < <(todo "${PLAN}")
    [[ ${#TODO[@]} -gt 0 ]] || { echo "every model of ${PLAN} is finished; submit the analysis alone by hand if needed"; exit 0; }
    chain "${PLAN}" "${TODO[@]}" ;;
  resubmit)
    PLAN="${LS_PLAN:?set LS_PLAN}"
    # LS-D2: one resubmission per plan, counted by its own marker (an LS-D1/D2 "add" also submits an analysis)
    [[ "$(n_stage "analysis_${PLAN}")" -ge 1 ]] || { echo "no chain of plan ${PLAN} yet"; exit 1; }
    ! grep -q "RESUBMIT plan=${PLAN} " "${ROOT}/jobs.txt" || { echo "the one resubmission of ${PLAN} was already made"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "earlier LS jobs still queued or running: ${a}"; exit 1; }
    # review finding 2: the first analysis wrote PENDING.json (no estimand) because a model was unfinished
    [[ -f "${ROOT}/analysis_${PLAN}/PENDING.json" && ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] \
      || { echo "no PENDING analysis of ${PLAN}: nothing to resubmit (or the analysis has run)"; exit 1; }
    mapfile -t TODO < <(todo "${PLAN}")
    [[ ${#TODO[@]} -gt 0 ]] || { echo "nothing unfinished"; exit 0; }
    echo "RESUBMISSION of ${TODO[*]} (resumes from saved items; log the reason in the runs note); the analysis after it is final"
    echo "$(date '+%F %T') RESUBMIT plan=${PLAN} models=${TODO[*]}" >> "${ROOT}/jobs.txt"
    LS_FINAL_SUB=1 chain "${PLAN}" "${TODO[@]}" ;;
  add)  # deviation LS-D1
    PLAN="${LS_PLAN:?set LS_PLAN}"
    # LS-D2: a further "add" is allowed while the plan's analysis has produced no estimate (no metrics.json) and no
    # resubmission was made. An earlier analysis job that runs before the new models finish writes PENDING.json only
    # (no estimand); the new analysis waits on it (pass its id in LS_AFTER) and on every model job, so it runs last;
    # if the earlier one ever ran last it would find metrics.json and refuse (run once).
    [[ ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] || { echo "the analysis of ${PLAN} has produced estimates: no further add"; exit 1; }
    ! grep -q "RESUBMIT plan=${PLAN} " "${ROOT}/jobs.txt" 2>/dev/null || { echo "${PLAN} was resubmitted: no further add"; exit 1; }
    IFS=: read -r -a WANT <<< "${LS_MODELS:?set LS_MODELS=a:b:c}"
    mapfile -t TODO < <(todo "${PLAN}")
    a=$(active)
    for m in "${WANT[@]}"; do
      printf '%s\n' "${TODO[@]}" | grep -qx "${m}" || { echo "${m}: not in plan ${PLAN} or already complete"; exit 1; }
      for id in ${a}; do   # never two jobs on one model's files
        grep -E " ${id} stage=[a-z_]+ model=${m} " "${ROOT}/jobs.txt" >/dev/null && { echo "${m}: LS job ${id} is queued or running"; exit 1; }
      done
    done
    for id in ${LS_AFTER//:/ }; do [[ "${id}" =~ ^[0-9]+$ ]] || { echo "LS_AFTER must be job ids"; exit 1; }; done
    if [[ -z "${LS_NO_SMOKE:-}" ]]; then
      "${SERVE2}" - "${ROOT}/smoke/readout.json" "${LS_MODELS}" <<'PY' || { echo "a requested model on a smoke list is not smoked cleanly (LS_NO_SMOKE=1 overrides, logged)"; exit 1; }
import json, sys
sys.path.insert(0, ".")
from wf.research.ls.frozen import SMOKE_MODELS
r = json.load(open(sys.argv[1]))["readout"]
listed = {m for ms in SMOKE_MODELS.values() for m in ms}
bad = [m for m in sys.argv[2].split(":") if m in listed and (r.get(m, {}).get("status") != "smoked"
                                                             or not r[m].get("tokenization_ok"))]
sys.exit(1 if bad else 0)
PY
    else
      echo "$(date '+%F %T') LS_NO_SMOKE=1 for ${LS_MODELS} (plan ${PLAN})" >> "${ROOT}/jobs.txt"
    fi
    materialize
    ids=()
    for m in "${WANT[@]}"; do
      # shellcheck disable=SC2046
      id=$(sub "${PLAN}" "${m}" "main_${PLAN}" $(resources "${m}" "${PLAN}" main) "${CODE}/pace/LS_gpu.sbatch") \
        || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "submission for ${m} failed; cancelled ${ids[*]:-nothing}"; exit 1; }
      ids+=("${id}")
      if [[ -n "${LS_THINK_EXTRA:-}" && "${m}" == "qwen3.8-27b" ]]; then
        # shellcheck disable=SC2046
        t=$(LS_THINK_EXTRA_SUB=1 sub "${PLAN}" "${m}" "thinkextra_${PLAN}" $(resources "${m}" "${PLAN}" think) \
            --dependency=afterany:"${id}" "${CODE}/pace/LS_gpu.sbatch") || { scancel "${ids[@]}"; echo "reasoning job failed; cancelled ${ids[*]}"; exit 1; }
        r=$(LS_THINK_EXTRA_SUB=1 sub "${PLAN}" "${m}" "thinkreport_${PLAN}" -p ice-cpu --dependency=afterany:"${t}" \
            "${CODE}/pace/LS_analysis.sbatch") || { scancel "${ids[@]}" "${t}"; echo "reasoning report failed; cancelled"; exit 1; }
        echo "reasoning extra: ${t} report ${r}"
      fi
    done
    # LS_AFTER ids that have already left the queue are dropped (sbatch refuses a dependency on a purged job id)
    after=()
    for id in ${LS_AFTER//:/ }; do squeue -h -j "${id}" -o %i 2>/dev/null | grep -qx "${id}" && after+=("${id}"); done
    dep=$(IFS=:; echo "${ids[*]}${after[*]:+:$(IFS=:; echo "${after[*]}")}")
    z=$(sub "${PLAN}" all "analysis_${PLAN}" -p ice-cpu --dependency=afterany:"${dep}" "${CODE}/pace/LS_analysis.sbatch") \
      || { scancel "${ids[@]}"; echo "analysis submission failed; cancelled ${ids[*]}"; exit 1; }
    echo "${ids[*]} ${z}" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
