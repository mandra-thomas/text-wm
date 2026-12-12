#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SIcal-dry
#SBATCH -t 1:00:00 --cpus-per-task=16 --mem=64G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SIcal/dryrun/dry_%j.out
# SIcal CPU dry run of the commit to be tagged: tests; probe files built and checked against the frozen hashes; the
# runner on the real model (a CPU smoke run, --dry-cpu), its resume, the smoke gate on it; the report on an empty run
# layout (partial layouts are covered by the CPU tests); the worker and report job scripts' control flow with every run refused for lack of time; the
# submission script in DRYRUN mode. No GPU; nothing submitted.
set -euo pipefail
D=/storage/ice1/2/1/gmat3/research/SIcal/dryrun; SRC=${SRC:?}
W=$D/w; rm -rf "$W"; mkdir -p "$W/root"; export W
git clone -q "$SRC" "$W/root/code"; cd "$W/root/code"; git checkout -q --detach "$(git -C "$SRC" rev-parse HEAD)"
echo "testing $(git log --oneline -1 | cut -c1-70)"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/root/code OMP_NUM_THREADS=16
BASE=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
echo "## 1 tests"; "$PY" -m pytest -q tests/research/test_sical.py 2>&1 | tail -3
echo "## 2 probe files"
"$PY" scripts/research/SIcal_build_probes.py --out-dir "$W/root/probes" --si2 /storage/ice1/2/1/gmat3/research/SI2/probes/probes_si2.jsonl
"$PY" scripts/research/SIcal_build_probes.py --check-dir "$W/root/probes" --expected pace/research/probes_sical.expected.json
echo "## 3 runner on the real model, CPU smoke run, resume, smoke gate"
T() { "$PY" -m wf.research.sical.run_cal --recipe R0 --seed 941 --base "$BASE" --probes-dir "$W/root/probes" --smoke --dry-cpu "$@"; }
time T --out "$W/root/smoke/A"
ls "$W/root/smoke/A"; cat "$W/root/smoke/A/competence.json"; tail -2 "$W/root/smoke/A/train_log.jsonl"
"$PY" -c "import json,collections; print(collections.Counter(json.loads(x)['line'] for x in open('$W/root/smoke/A/scores_neU.jsonl')))"
T --out "$W/root/smoke/A" | grep -q "done already" && echo "ok: resume skips a finished run"
rm "$W/root/smoke/A/DONE"; time T --out "$W/root/smoke/A"; grep -o '"scored_from_reloaded_bf16_adapter": [a-z]*' "$W/root/smoke/A/competence.json"
"$PY" scripts/research/SIcal_analysis.py smoke "$W/root/smoke/A" "$W/root/probes" "$W/smoke_gate.json"; echo "smoke gate exit $?"
echo "## 4 report on an empty run layout"
mkdir -p "$W/root/runs"; "$PY" scripts/research/SIcal_analysis.py report "$W/root/runs" "$W/root/probes" "$W/an"; sed -n 1,30p "$W/an/SIcal_report.md"
echo "## 5 the job scripts, every run refused for lack of time"
git -c user.name=d -c user.email=d@l tag -a research-SIcal-design-frozen-dryrun -m d
rc=0; R=$W/root WORKER=A EST_RT=9999 EST_SHORT=9999 bash pace/research/SIcal_job.sbatch || rc=$?
echo "worker exit $rc (0 expected: the finished smoke run of step 3 is skipped, its gate passes, every run is refused)"
[[ $rc == 0 ]]
rm -rf "$W/root/smoke" "$W/root/gates"
rc=0; R=$W/root WORKER=B EST_RT=9999 EST_SHORT=9999 bash pace/research/SIcal_job.sbatch || rc=$?
echo "worker exit $rc (1 expected: no smoke run could start, so the smoke gate fails)"; [[ $rc == 1 ]]
rm -rf "$W/root/analysis"; R=$W/root bash pace/research/SIcal_report.sbatch | tail -3
echo "## 6 submission, DRYRUN"
DRYRUN=1 R=$W/root bash pace/research/SIcal_submit.sh
echo "DRY RUN OK"
