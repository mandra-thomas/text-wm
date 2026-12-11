#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2-dry
#SBATCH -t 1:30:00 --cpus-per-task=8 --mem=48G
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2/dryrun/dry_%j.out
# SI2 CPU dry run (no GPU): tokenization, probe file, the training loop's four item paths, the natural-stream
# identity check (CON at lambda 0 must reproduce N), scoring, resume, gates, analysis.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SI2/dryrun
cd "$R/code"
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$R/code OMP_NUM_THREADS=8
BASE=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
echo "1 tokcheck"; "$PY" - <<PYEOF
import json, sys
from transformers import AutoTokenizer
from wf.research.si2 import tokcheck2
t = AutoTokenizer.from_pretrained("$BASE")
r = tokcheck2.run_all(t)
print(json.dumps(r)[:1500]); sys.exit(0 if r["pass"] else 3)
PYEOF
echo "2 probes"; "$PY" scripts/research/SI2_build_probes.py --out "$R/probes_si2.jsonl"
"$PY" scripts/research/SI2_build_probes.py --check "$R/probes_si2.jsonl" --expected pace/research/probes_si2.expected.json
"$PY" - <<PYEOF
import json
rows = [json.loads(l) for l in open("$R/probes_si2.jsonl")]
keep, seen = [], {}
for r in rows:
    k = (r["set"], r["stratum"])
    if seen.get(k, 0) < 4:
        keep.append(r); seen[k] = seen.get(k, 0) + 1
open("$R/probes_mini.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in keep))
print("mini probes", len(keep))
PYEOF
T="$PY -m wf.research.si2.run2 --base $BASE --probes $R/probes_mini.jsonl --lr 1e-3 --n-train 32 --n-val 8 --bs 8 --dtype float32 --seed 901"
echo "3 N"; $T --arm N --out "$R/runs/N" --no-score
echo "4 CON lambda 0 (must equal N's natural loss)"; $T --arm CON --lam 0 --out "$R/runs/CON0" --no-score
"$PY" - <<PYEOF
import json
a = [json.loads(l) for l in open("$R/runs/N/train_log.jsonl")]
b = [json.loads(l) for l in open("$R/runs/CON0/train_log.jsonl")]
print("N   ", [round(x["loss_nat"], 6) for x in a]); print("CON0", [round(x["loss_nat"], 6) for x in b])
assert len(a) == len(b) and all(abs(x["loss_nat"] - y["loss_nat"]) < 1e-5 for x, y in zip(a, b)), "natural stream differs"
print("natural stream identical")
PYEOF
echo "5 CON AUX SEL NSEL NCON AUXDUP DUP RND"
for A in CON AUX SEL NSEL NCON AUXDUP DUP RND; do
  echo "--- $A"; $T --arm $A --out "$R/runs/$A" --score-sets ho
  grep -h loss "$R/runs/$A/train_log.jsonl" | tail -1; "$PY" -c "import json;d=json.load(open('$R/runs/$A/train_meta.json'));print(d['n_items_per_epoch'], d['pairs_aligned_share'], d['leak_check'])"
done
echo "6 resume"
rm "$R/runs/CON/DONE"; head -3 "$R/runs/CON/scores_final.jsonl" > "$R/x"; printf '{"probe_id": "torn' >> "$R/x"; mv "$R/x" "$R/runs/CON/scores_final.jsonl"
$T --arm CON --out "$R/runs/CON" --score-sets ho; wc -l < "$R/runs/CON/scores_final.jsonl"
ls -la "$R/runs/CON/adapter_final" | head
echo "7 consistency value"
"$PY" - <<PYEOF
import torch, numpy as np
from wf.research.house import run as B
from wf.research.si import world as W
from wf.research.si2 import data2 as D, train2 as T, run2 as R2
tok, model = B.load_model("$BASE", dtype=torch.float32)
d = D.build(W.E1, "CON", 60, 901)
enc = R2.encode_batch(tok, [s for it in d.items[0][:4] for s in it[1:]], 512)
pairs = [(enc[2*i], enc[2*i+1]) for i in range(4)]
print("aligned", [T.pair_aligned(*p) for p in pairs])
with torch.no_grad():
    c = float(T.consistency_sum(model, pairs, tok.pad_token_id, torch.device("cpu")))
    z = float(T.consistency_sum(model, [(p[0], p[0]) for p in pairs], tok.pad_token_id, torch.device("cpu")))
print("consistency sum different lines", c, "same line", z)
assert c > 0 and abs(z) < 1e-4
PYEOF
echo "8 gates on mini"; mkdir -p "$R/g"; "$PY" scripts/research/SI2_gate.py smoke "$R/runs" "$R/probes_mini.jsonl" "$R/g/smoke.json" deadbeef || true
cat "$R/g/smoke.json" | head -c 1500
"$PY" scripts/research/SI2_budget.py --cap 10 --next-est-h 0.2 || true
"$PY" -m pytest -q tests/research/test_si2.py 2>&1 | tail -3
"$PY" -c "import matplotlib; print('matplotlib', matplotlib.__version__)" || echo "no matplotlib"
echo "DRY RUN OK"
