#!/usr/bin/env bash
# LS (Paper A, studies 3 and 5) submission from the ICE login node, in the frozen checkout, by the coordinator after
# owner approval and a ledger reservation. Modelled on pace/W2s2_submit.sh (origin/research/W2s2).
#   LS_PLAN=minimal pace/LS_submit.sh smoke     # contrast-blind timing smoke of the plan's new models (one L40S job,
#                                               # <= 0.3 GPU-h) + readout and cost projection (CPU, afterany)
#   LS_PLAN=minimal pace/LS_submit.sh chain     # one GPU job per model of the plan, in parallel; analysis (CPU) afterany
#   LS_PLAN=minimal pace/LS_submit.sh resubmit  # the ONE resubmission of the chain's unfinished models (resumes)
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
       LS_SMOKE_READOUT="${LS_SMOKE_READOUT_SUB:-}" LS_FINAL="${LS_FINAL_SUB:-}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) plan=${plan} ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

resources() {  # <model> <plan> <stage: main|think> -> sbatch resource arguments
  # Time limits: 1.5 x the upper projection at the program's measured rates (smoke.project; review finding 5); GPU
  # time is charged as used, the limit only bounds a stuck job. Large models get one card of 80 GB.
  "${SERVE2}" - "$1" "$2" "$3" "${ROOT}/smoke/readout.json" <<'PY'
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
print(f"-p coc-gpu,ice-gpu --gres=gpu:1 --constraint={m.gpu} --mem={m.mem_gb}G -t {minutes // 60}:{minutes % 60:02d}:00")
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
  dep=$(IFS=:; echo "${ids[*]}")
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
    [[ "$(n_stage "analysis_${PLAN}")" == 1 ]] || { echo "the one resubmission is allowed only after exactly one chain of this plan"; exit 1; }
    a=$(active); [[ -z "${a// /}" ]] || { echo "earlier LS jobs still queued or running: ${a}"; exit 1; }
    # review finding 2: the first analysis wrote PENDING.json (no estimand) because a model was unfinished
    [[ -f "${ROOT}/analysis_${PLAN}/PENDING.json" && ! -f "${ROOT}/analysis_${PLAN}/metrics.json" ]] \
      || { echo "no PENDING analysis of ${PLAN}: nothing to resubmit (or the analysis has run)"; exit 1; }
    mapfile -t TODO < <(todo "${PLAN}")
    [[ ${#TODO[@]} -gt 0 ]] || { echo "nothing unfinished"; exit 0; }
    echo "RESUBMISSION of ${TODO[*]} (resumes from saved items; log the reason in the runs note); the analysis after it is final"
    LS_FINAL_SUB=1 chain "${PLAN}" "${TODO[@]}" ;;
  *) echo "unknown stage"; exit 1 ;;
esac
