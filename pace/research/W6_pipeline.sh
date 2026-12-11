#!/bin/bash
# W6: the whole study in order, CPU only, one node (W6 design, section 9). Called by W6.sbatch; safe to run again at
# any time: every training run is skipped when its DONE file exists, so a second run picks up whatever the first left.
#
#   gate -> screen pretraining -> screen -> screen analysis (expansion gate) -> [expansion, only if gate2 passes] -> final
#
# Nothing after the competence gate runs unless gate.json says "pass": true; the expansion runs only if gate2.json does.
# A failed competence gate is final: it is never retried, and the final report says so. A step that fails for an
# infrastructure reason is logged and does not stop the final analysis, which lists excluded and missing runs; it
# leaves the study marked incomplete, so the continuation job tries it again (a training run that raised an error is
# tried once more by the continuation job, and no further).
set -uo pipefail
CODE=${1:?code dir}; OUT=${2:?output dir}; PROBES=${3:?probe file}
PY=${PY:-/storage/ice1/2/1/gmat3/envs/train/bin/python}
W=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH=$CODE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 W6_THREADS=1
cd "$CODE" || exit 2
R=pace/research
say() { echo "[W6 $(date '+%m-%d %H:%M:%S')] $*"; }
step() { say "start: $1"; shift; "$@"; local rc=$?; say "exit $rc"; return $rc; }
passes() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)" 2>/dev/null; }
infra() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('run_errors') else 1)" 2>/dev/null; }
left=0      # 1 when something an infrastructure failure left undone should be tried again by the continuation job
mkdir -p "$OUT/gate" "$OUT/runs" "$OUT/screen" "$OUT/analysis"
[[ -f "$OUT/PIPELINE_COMPLETE" ]] && { say "already complete"; exit 0; }

# 1. smoke and competence gate. An existing verdict is kept, except one that failed for an infrastructure reason,
#    which is redone once.
if [[ -f "$OUT/gate.json" ]] && ! passes "$OUT/gate.json" && infra "$OUT/gate.json" && [[ ! -f "$OUT/gate.retried" ]]; then
  say "the gate failed with run errors (infrastructure); redoing it once"
  mv "$OUT/gate.json" "$OUT/gate.first.json"; touch "$OUT/gate.retried"
fi
[[ -f "$OUT/gate.json" ]] || step "gate" "$PY" scripts/research/W6_gate.py --root "$OUT/gate" --probes "$PROBES" \
    --out "$OUT/gate.json" --workers "$W"
if passes "$OUT/gate.json"; then
  # 2. screen
  for list in W6_pre_s1.txt W6_s1.txt; do
    step "screen $list" "$PY" -m wf.research.w6.batch --runlist "$R/$list" --outroot "$OUT/runs" --probes "$PROBES" \
        --workers "$W" --gate "$OUT/gate.json" || left=1
  done
  # 3. screen analysis and the expansion gate (recomputed whenever the screen is incomplete)
  step "screen analysis" "$PY" scripts/research/W6_analysis.py --root "$OUT/runs" --probes "$PROBES" \
      --gate "$OUT/gate.json" --stage screen --out "$OUT/screen" --workers "$W" || left=1
  # 4. expansion
  if passes "$OUT/screen/gate2.json"; then
    for list in W6_pre_s2.txt W6_s2.txt; do
      step "expansion $list" "$PY" -m wf.research.w6.batch --runlist "$R/$list" --outroot "$OUT/runs" \
          --probes "$PROBES" --workers "$W" --gate "$OUT/gate.json" --expansion-gate "$OUT/screen/gate2.json" || left=1
    done
  else
    say "the expansion gate did not pass: no expansion"
  fi
else
  say "the competence gate did not pass: nothing else runs"
  # A gate that produced no verdict, or failed with run errors and has not been redone, is an infrastructure failure.
  [[ -f "$OUT/gate.json" ]] || left=1
  infra "$OUT/gate.json" && [[ ! -f "$OUT/gate.retried" ]] && left=1
fi
# 5. final analysis, always
step "final analysis" "$PY" scripts/research/W6_analysis.py --root "$OUT/runs" --probes "$PROBES" \
    --gate "$OUT/gate.json" --gate2 "$OUT/screen/gate2.json" --stage final --out "$OUT/analysis" --workers "$W" \
  && [[ $left == 0 ]] && touch "$OUT/PIPELINE_COMPLETE"
say "complete: $([[ -f "$OUT/PIPELINE_COMPLETE" ]] && echo yes || echo "no (left=$left)")"
du -sh "$(dirname "$OUT")" 2>/dev/null || true
say "done"
