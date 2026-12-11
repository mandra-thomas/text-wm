#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2-dry
#SBATCH -t 1:30:00 --cpus-per-task=16 --mem=96G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2/dryrun/dry_%j.out
# SI2 CPU dry run at the commit to be tagged. No GPU, no real submission: sbatch is a stub wherever the real scripts
# would submit. SRC is the checkout to test (its HEAD is what is being tested).
set -euo pipefail
D=/storage/ice1/2/1/gmat3/research/SI2/dryrun
SRC=${SRC:?}
W=$D/w; rm -rf "$W"; mkdir -p "$W"; export W
# a throwaway study root with its own clone and a local tag, so the real job scripts and their guard can run
R=$W/root; mkdir -p "$R/probes"
git clone -q "$SRC" "$R/code"; cd "$R/code"; git checkout -q --detach "$(git -C "$SRC" rev-parse HEAD)"
echo "testing $(git log --oneline -1 | cut -c1-70)"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$R/code OMP_NUM_THREADS=5
export BASE=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
echo "## 1 tests"; "$PY" -m pytest -q tests/research/test_si2.py 2>&1 | tail -4
echo "## 2 probes"; "$PY" scripts/research/SI2_build_probes.py --out "$R/probes/probes_si2.jsonl"
"$PY" scripts/research/SI2_build_probes.py --check "$R/probes/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json
"$PY" - <<'PYEOF'
import json, os
w = os.environ["W"]
keep, seen = [], {}
for r in map(json.loads, open(w + "/root/probes/probes_si2.jsonl")):
    k = (r["set"], r["stratum"], r.get("value"))
    if seen.get(k, 0) < 4:
        keep.append(r); seen[k] = seen.get(k, 0) + 1
open(w + "/mini.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in keep))
print("mini probes", len(keep))
PYEOF
echo "## 3 loss functions against B's and against brute force"
"$PY" - <<'PYEOF'
import os, torch
from wf.research.house import run as B
from wf.research.si import world as W
from wf.research.si2 import data2 as D, run2 as R2, train2 as T
tok, model = B.load_model(os.environ["BASE"], dtype=torch.float32)
nat, aux = R2.encode_data(B, tok, D.build(W.E1, "CON", 60, 901), 512)
cpu = torch.device("cpu")
with torch.no_grad():
    a, b = T.nll_sum(model, *T._collate(nat[:8], tok.pad_token_id, cpu)), B.weighted_loss(model, *B.collate(nat[:8], tok.pad_token_id, cpu))
    print("nll_sum", float(a[0]), "B", float(b[0])); assert abs(float(a[0] - b[0])) < 1e-2 and float(a[1]) == float(b[1])
    pairs = [(x[1], x[2]) for x in aux[0][:4]]
    c = float(T.consistency_sum(model, pairs, tok.pad_token_id, cpu)); ref = 0.0
    for p in pairs:
        l0, l1 = (torch.log_softmax(model(torch.tensor([e[0]])).logits[0].float()[torch.as_tensor(T.reply_positions(e[1]) - 1)], -1) for e in p)
        ref += 0.5 * float((l0.exp() * (l0 - l1)).sum() + (l1.exp() * (l1 - l0)).sum())
    print("consistency", c, "brute force", ref); assert abs(c - ref) < 1e-3 * max(1, ref)
PYEOF
run() { "$PY" -m wf.research.si2.run2 --base "$BASE" --probes "$W/mini.jsonl" --lr 1e-3 --n-val 8 --bs 8 --dtype float32 "$@" > "$W/log_$(echo "$*" | tr -c 'A-Za-z0-9\n' '_' | cut -c1-40)_$RANDOM.txt" 2>&1 || { echo "RUN FAILED: $*"; return 1; }; }
waitall() { local p rc=0; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }
echo "## 4 natural stream (N against CON at weight 0) and the three smoke runs"
run --arm N --seed 901 --n-train 24 --out "$W/n" --no-score & A=$!
run --arm CON --lam 0 --seed 901 --n-train 24 --out "$W/con0" --no-score & B=$!
run --arm CON --seed 901 --n-train 24 --out "$W/smoke/CON" --tokcheck & C=$!
waitall $A $B $C
run --arm AUX --seed 901 --n-train 24 --out "$W/smoke/AUX" --tokcheck --score-sets ho & A=$!
run --arm SEL --seed 901 --n-train 24 --out "$W/smoke/SEL" --tokcheck --score-sets ho & B=$!
waitall $A $B
"$PY" - <<'PYEOF'
import os
from safetensors.torch import load_file
w = os.environ["W"]
a, b = (load_file(f"{w}/{x}/adapter_final/adapter_model.safetensors") for x in ("n", "con0"))
d = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
print("largest weight difference", d); assert d < 1e-6
PYEOF
echo "## 5 smoke gate on real runs"
"$PY" scripts/research/SI2_gate.py smoke "$W/smoke" "$W/mini.jsonl" "$W/smoke.json" x
"$PY" -c "import json,os,sys; sys.exit(0 if json.load(open(os.environ['W']+'/smoke.json'))['pass'] else 1)"
echo "## 6 resume from a torn score file"
K=$W/smoke/CON; rm "$K/DONE"; cp "$K/scores_final.jsonl" "$W/full.txt"; { head -3 "$W/full.txt"; printf '{"probe_id": "torn'; } > "$K/scores_final.jsonl"
run --arm CON --seed 901 --n-train 24 --out "$K" --tokcheck
"$PY" - <<'PYEOF'
import json, os
w = os.environ["W"]
k = lambda f: {(r["probe_id"], r["line"]): r["L_first"] for r in map(json.loads, open(f))}
a, b = k(w + "/full.txt"), k(w + "/smoke/CON/scores_final.jsonl")
assert a.keys() == b.keys()
print("rows", len(a), "largest change after reloading the saved adapter (nats)", max(abs(a[q] - b[q]) for q in a))
PYEOF
echo "## 7a other arms; stage-1 gate on real runs"
for G in "N:0 N:1 N:2" "N:3 CON:3 NCON:3" "AUX:3 AUXDUP:3 SEL:3" "DUP:3 NSEL:3 RND:3"; do
  P=(); for X in $G; do run --arm "${X%:*}" --seed "${X#*:}" --n-train 16 --out "$W/runs/${X%:*}/seed${X#*:}" & P+=($!); done; waitall "${P[@]}"
done
"$PY" scripts/research/SI2_gate.py stage1 "$W/runs" "$W/mini.jsonl" "$W/stage1.json"; head -c 600 "$W/stage1.json"; echo
"$PY" scripts/research/SI2_analysis.py "$W/runs" "$W/mini.jsonl" "$W/stage1.json" "$W/an_fail"; sed -n 1,30p "$W/an_fail/SI2_report.md"
echo "## 7b report with a passing gate and six blocks (seed 3's real runs, copied)"
for A in N CON NCON AUX AUXDUP; do for S in 4 5 6 7 8; do cp -r "$W/runs/$A/seed3" "$W/runs/$A/seed$S"; done; done
"$PY" - <<'PYEOF'
import json, os, random
w = os.environ["W"]
g = json.load(open(w + "/stage1.json"))
g.update({"pass": True, "existence_on": ["sup", "ho"], "blocks": ["N", "CON", "NCON", "AUX", "AUXDUP"], "exploratory": ["SEL", "DUP", "NSEL", "RND"]})
g["checks"] = {k: True for k in g["checks"]}
json.dump(g, open(w + "/stage1_pass.json", "w"))
random.seed(0)
for a in ("N", "CON", "NCON", "AUX", "AUXDUP"):              # give the copied seeds distinct values
    for s in range(4, 9):
        f = f"{w}/runs/{a}/seed{s}/scores_final.jsonl"
        rows = [json.loads(x) for x in open(f)]
        for r in rows:
            r["L_first"] += random.gauss(0, .3); r["L_full"] += random.gauss(0, .3)
        open(f, "w").write("".join(json.dumps(r) + "\n" for r in rows))
PYEOF
"$PY" scripts/research/SI2_analysis.py "$W/runs" "$W/mini.jsonl" "$W/stage1_pass.json" "$W/an_pass"; sed -n 1,42p "$W/an_pass/SI2_report.md"; ls "$W/an_pass"
echo "## 8 the real job scripts, with a stub sbatch"
git -c user.name=dry -c user.email=dry@localhost tag -a research-SI2-design-frozen-dryrun -m dryrun
mkdir -p "$W/bin" "$R/logs"
cat > "$W/bin/sbatch" <<'STUB'
#!/bin/bash
n=$(( $(cat "$W/sbatch_n" 2>/dev/null || echo 900000) + 1 )); echo $n > "$W/sbatch_n"
echo "$n STAGE=$STAGE PART=${PART:-} R=$R slurm_vars=$(env | grep -c '^SLURM_') :: $*" >> "$W/sbatch_calls"; echo $n
STUB
chmod +x "$W/bin/sbatch"; export PATH=$W/bin:$PATH
JOB=pace/research/SI2_job.sbatch
check() { if [[ "$2" == "$3" ]]; then echo "ok: $1 (exit $2)"; else echo "BAD: $1 exit $2, wanted $3"; exit 1; fi; }
rc=0; R=$R bash pace/research/SI2_submit.sh || rc=$?; check "submit on a fresh root" $rc 0
rc=0; STAGE=start EST_MIN=9999 R=$R bash $JOB || rc=$?; check "start: no time for any run, so the smoke gate fails" $rc 1
rc=0; STAGE=release R=$R bash $JOB || rc=$?; check "release: no stage-1 gate, nothing submitted" $rc 2
[[ $(wc -l < "$W/sbatch_calls") == 2 ]] || { echo "BAD: submitted without a gate"; exit 1; }
cp "$W/stage1.json" "$R/gates/stage1_gate.json"
rc=0; STAGE=release R=$R bash $JOB || rc=$?; check "release: failed gate, nothing submitted" $rc 2
rc=0; STAGE=blocks PART=0 EST_MIN=9999 R=$R bash $JOB || rc=$?; check "worker: failed gate, no work" $rc 1
[[ $(wc -l < "$W/sbatch_calls") == 2 ]] || { echo "BAD: submitted on a failed gate"; exit 1; }
cp "$W/stage1_pass.json" "$R/gates/stage1_gate.json"
rc=0; STAGE=release R=$R bash $JOB || rc=$?; check "release: passed gate, both workers submitted" $rc 0
rc=0; STAGE=release R=$R bash $JOB || rc=$?; check "release again: nothing more submitted" $rc 0
[[ $(wc -l < "$W/sbatch_calls") == 4 ]] || { echo "BAD: wrong number of submissions"; exit 1; }
rc=0; STAGE=blocks PART=1 EST_MIN=9999 R=$R bash $JOB || rc=$?; check "worker: passed gate, no time left, report only" $rc 0
rc=0; R=$R bash pace/research/SI2_submit.sh || rc=$?; check "submit refuses a root that is not fresh" $rc 1
cat "$W/sbatch_calls"; cat "$R/gates"/submitted_B*.json; ls "$R/analysis"
export PATH=${PATH#"$W/bin:"}
"$PY" - <<'PYEOF'
import importlib.util
from pathlib import Path
sp = importlib.util.spec_from_file_location("r", "scripts/research/SI2_release.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
root = Path("/storage/ice1/2/1/gmat3/research/SI2")
for k in (0, 1):
    c = m.worker_cmd(root, k); r = m.sh([c[0], "--test-only", *c[1:]], env=m.clean_env(root, k))
    print("test-only", r.returncode, r.stdout, r.stderr); assert r.returncode == 0
q = m.sh(["squeue", "-h", "-n", "SI2-B0", "-o", "%i"]); print("squeue", q.returncode, repr(q.stdout)); assert q.returncode == 0
PYEOF
echo "DRY RUN OK"
