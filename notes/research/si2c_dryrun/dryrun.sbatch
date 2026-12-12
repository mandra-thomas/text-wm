#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2c-dry
#SBATCH -t 1:00:00 --cpus-per-task=16 --mem=64G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2c/dryrun/dry_%j.out
# SI2c CPU dry run of the commit to be tagged: tests, the level runner (real model, tiny runs, all three levels in
# parallel), the smoke gate on them, the report on run folders laid out as the job lays them out, and the job script's
# control flow with runs refused for lack of time. No GPU; nothing submitted.
set -euo pipefail
D=/storage/ice1/2/1/gmat3/research/SI2c/dryrun; SRC=${SRC:?}
W=$D/w; rm -rf "$W"; mkdir -p "$W/root/probes"; export W
git clone -q "$SRC" "$W/root/code"; cd "$W/root/code"; git checkout -q --detach "$(git -C "$SRC" rev-parse HEAD)"
echo "testing $(git log --oneline -1 | cut -c1-70)"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/root/code OMP_NUM_THREADS=5
BASE=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
cp /storage/ice1/2/1/gmat3/research/SI2/probes/probes_si2.jsonl "$W/root/probes/"
"$PY" scripts/research/SI2_build_probes.py --check "$W/root/probes/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json
echo "## 1 tests"; "$PY" -m pytest -q tests/research/test_si2c.py tests/research/test_si2.py 2>&1 | tail -2
"$PY" - <<'PYEOF'
import json, os
w = os.environ["W"]; keep, seen = [], {}
for r in map(json.loads, open(w + "/root/probes/probes_si2.jsonl")):
    k = (r["set"], r["stratum"], r.get("value"))
    if r["set"] != "onpol" and seen.get(k, 0) < 3:
        keep.append(r); seen[k] = seen.get(k, 0) + 1
open(w + "/mini.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in keep)); print("mini probes", len(keep))
PYEOF
echo "## 2 level runner, three levels at once (smoke layout and run layout)"
T() { "$PY" -m wf.research.si2c.run_c --base "$BASE" --probes "$W/mini.jsonl" --lr 1e-3 --n-val 8 --bs 8 --dtype float32 "$@"; }
P=()
for LV in L0 L1 L2; do T --level $LV --seed 931 --n-train 300 --out "$W/smoke/$LV" --tokcheck --score-sets ho > "$W/log_$LV.txt" 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait "$p"; done
for LV in L0 L1 L2; do tail -1 "$W/smoke/$LV/train_log.jsonl"; cat "$W/smoke/$LV/level.json"; echo; done
"$PY" scripts/research/SI2c_analysis.py smoke "$W/smoke" "$W/mini.jsonl" "$W/smoke.json"
"$PY" -c "import json,os,sys; g=json.load(open(os.environ['W']+'/smoke.json')); print(g['lock_support']); sys.exit(0 if g['pass'] else 1)"
rc=0; T --level L2 --seed 931 --n-train 300 --out "$W/smoke/L0" --score-sets ho || rc=$?; [[ $rc != 0 ]] && echo "ok: wrong level refused"
P=()
for LV in L0 L1 L2; do for S in 30 31 32; do T --level $LV --seed $S --n-train 16 --out "$W/runs/$LV/seed$S" --score-sets sup,ho,nm_sup,nm_ho > "$W/log_${LV}_$S.txt" 2>&1 & P+=($!); done; for p in "${P[@]}"; do wait "$p"; done; P=(); done
"$PY" scripts/research/SI2c_analysis.py report "$W/runs" "$W/mini.jsonl" "$W/an"; sed -n 1,25p "$W/an/SI2c_report.md"
echo "## 3 the job script itself, every run refused for lack of time"
cd "$W/root/code"; git -c user.name=d -c user.email=d@l tag -a research-SI2c-design-frozen-dryrun -m d
rc=0; R=$W/root EST_MIN=9999 bash pace/research/SI2c_job.sbatch || rc=$?
echo "job exit $rc (1 expected: no smoke run could start, so the smoke gate fails and the report is written)"; [[ $rc == 1 ]]; ls "$W/root/analysis"
echo "DRY RUN OK"
