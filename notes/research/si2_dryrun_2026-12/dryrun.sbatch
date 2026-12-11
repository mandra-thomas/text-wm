#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2-dry
#SBATCH -t 1:30:00 --cpus-per-task=8 --mem=48G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2/dryrun/dry_%j.out
# SI2 CPU dry run (no GPU): tokenization, probe file, training loop checks against B's code, all item kinds, scoring,
# resume, both gates on real run folders, the report, the worker submission command (--test-only), the test suite.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SI2/dryrun
cd "$R/code"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$R/code OMP_NUM_THREADS=8
export BASE=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
W=$R/w; rm -rf "$W"; mkdir -p "$W"; export W
echo "## 1 tests"; "$PY" -m pytest -q tests/research/test_si2.py 2>&1 | tail -4
echo "## 2 probes"; "$PY" scripts/research/SI2_build_probes.py --out "$R/probes_si2.jsonl"
"$PY" scripts/research/SI2_build_probes.py --check "$R/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json
"$PY" - <<'PYEOF'
import json, os
rows = [json.loads(x) for x in open(os.environ["W"] + "/../probes_si2.jsonl")]
keep, seen = [], {}
for r in rows:
    k = (r["set"], r["stratum"], r.get("value"))
    if seen.get(k, 0) < 4:
        keep.append(r); seen[k] = seen.get(k, 0) + 1
open(os.environ["W"] + "/mini.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in keep))
print("mini probes", len(keep))
PYEOF
echo "## 3 loss functions against B's and against brute force"
"$PY" - <<'PYEOF'
import os, torch, numpy as np
from wf.research.house import run as B
from wf.research.si import world as W
from wf.research.si2 import data2 as D, run2 as R2, train2 as T
tok, model = B.load_model(os.environ["BASE"], dtype=torch.float32)
d = D.build(W.E1, "CON", 60, 901)
nat, aux = R2.encode_data(B, tok, d, 512)
cpu = torch.device("cpu")
ids, att, w = T._collate(nat[:8], tok.pad_token_id, cpu)
with torch.no_grad():
    a, b = T.nll_sum(model, ids, att, w), B.weighted_loss(model, *B.collate(nat[:8], tok.pad_token_id, cpu))
    print("nll_sum", float(a[0]), "B", float(b[0]), float(a[1]), float(b[1]))
    assert abs(float(a[0] - b[0])) < 1e-2 and float(a[1]) == float(b[1])
    pairs = [(x[1], x[2]) for x in aux[0][:4]]
    assert all(T.pair_aligned(*p) for p in pairs)
    c = float(T.consistency_sum(model, pairs, tok.pad_token_id, cpu))
    ref = 0.0
    for p in pairs:
        lps = []
        for e in p:
            lg = model(torch.tensor([e[0]])).logits[0].float()
            lps.append(torch.log_softmax(lg[torch.as_tensor(T.reply_positions(e[1]) - 1)], -1))
        ref += 0.5 * float((lps[0].exp() * (lps[0] - lps[1])).sum() + (lps[1].exp() * (lps[1] - lps[0])).sum())
    print("consistency", c, "brute force", ref, "same pair", float(T.consistency_sum(model, [(p[0], p[0]) for p in pairs], tok.pad_token_id, cpu)))
    assert abs(c - ref) < 1e-3 * max(1, ref)
    print("divergence", T.pair_divergence(model, pairs, tok.pad_token_id, cpu))
PYEOF
T="$PY -m wf.research.si2.run2 --base $BASE --probes $W/mini.jsonl --lr 1e-3 --n-val 8 --bs 8 --dtype float32"
echo "## 4 natural stream: N against CON at weight 0"
$T --arm N --seed 901 --n-train 24 --out "$W/n" --no-score; $T --arm CON --lam 0 --seed 901 --n-train 24 --out "$W/con0" --no-score
"$PY" - <<'PYEOF'
import json, os
from safetensors.torch import load_file
w = os.environ["W"]
a, b = (load_file(f"{w}/{x}/adapter_final/adapter_model.safetensors") for x in ("n", "con0"))
d = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
print("largest weight difference", d); assert d < 1e-6
PYEOF
echo "## 5 smoke runs and gate"
$T --arm CON --seed 901 --n-train 24 --out "$W/smoke/CON" --tokcheck
$T --arm AUX --seed 901 --n-train 24 --out "$W/smoke/AUX" --tokcheck --score-sets ho
$T --arm SEL --seed 901 --n-train 24 --out "$W/smoke/SEL" --tokcheck --score-sets ho
"$PY" scripts/research/SI2_gate.py smoke "$W/smoke" "$W/mini.jsonl" "$W/smoke.json" x
"$PY" -c "import json,os,sys; sys.exit(0 if json.load(open(os.environ['W']+'/smoke.json'))['pass'] else 1)"
cat "$W/smoke/CON/val.json"; echo; tail -1 "$W/smoke/CON/train_log.jsonl"; ls -la "$W/smoke/CON/adapter_final"
echo "## 6 resume from a torn score file"
D=$W/smoke/CON; rm "$D/DONE"; sort "$D/scores_final.jsonl" > "$W/full.txt"; head -3 "$D/scores_final.jsonl" > "$W/x"; printf '{"probe_id": "torn' >> "$W/x"; mv "$W/x" "$D/scores_final.jsonl"
$T --arm CON --seed 901 --n-train 24 --out "$D" --tokcheck
"$PY" - <<'PYEOF'
import json, os
w = os.environ["W"]
k = lambda f: {(r["probe_id"], r["line"]): r["L_first"] for r in map(json.loads, open(f))}
a, b = k(w + "/full.txt"), k(w + "/smoke/CON/scores_final.jsonl")
assert a.keys() == b.keys()
print("rows", len(a), "largest change after reloading the saved adapter (nats)", max(abs(a[q] - b[q]) for q in a))
PYEOF
echo "## 7 other arms, stage-1 gate, report"
for A in NCON AUXDUP DUP NSEL RND; do $T --arm $A --seed 3 --n-train 16 --out "$W/runs/$A/seed3"; done
for S in 0 1 2 3; do $T --arm N --seed $S --n-train 16 --out "$W/runs/N/seed$S"; done
"$PY" scripts/research/SI2_gate.py stage1 "$W/runs" "$W/mini.jsonl" "$W/stage1.json"
"$PY" scripts/research/SI2_analysis.py "$W/runs" "$W/mini.jsonl" "$W/stage1.json" "$W/analysis"; ls "$W/analysis"
echo "## 8 worker submission from a compute node, test only"
"$PY" - <<'PYEOF'
import importlib.util, subprocess
from pathlib import Path
sp = importlib.util.spec_from_file_location("r", "scripts/research/SI2_release.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
root = Path("/storage/ice1/2/1/gmat3/research/SI2")
c = m.worker_cmd(root, 0); r = m.sh([c[0], "--test-only", *c[1:]], env=m.clean_env(root, 0))
print(r.returncode, r.stdout, r.stderr); assert r.returncode == 0; q = m.sh(["squeue", "-h", "-n", "SI2-B0", "-o", "%i"]); print("squeue", q.returncode, repr(q.stdout))
PYEOF
echo "DRY RUN OK"
