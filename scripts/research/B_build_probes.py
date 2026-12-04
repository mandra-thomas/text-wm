"""Build the shared evaluation probes of the house training study (both generators) with exact references.

    python scripts/research/B_build_probes.py OUT_DIR [--seed 2026] [--n-main 1200] [--n-gen 600]
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.house import data as D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--gen", default=None, help="build one generator only (output probes_<gen>.jsonl)")
ap.add_argument("--n-main", type=int, default=1200); ap.add_argument("--n-gen", type=int, default=600)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t = time.time(); rows = []
gens = [a.gen] if a.gen else sorted(D.W.GENERATORS)
for gen in gens:
    rows += D.build_probes(gen, a.seed, a.n_main, a.n_gen)
p = out / (f"probes_{a.gen}.jsonl" if a.gen else "probes.jsonl")
with open(p, "w") as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + "\n")
sha = hashlib.sha256(p.read_bytes()).hexdigest()
json.dump({"n": len(rows), "seed": a.seed, "n_main": a.n_main, "n_gen": a.n_gen, "sha256": sha,
           "sec": round(time.time() - t, 1)}, open(out / (f"probes_meta_{a.gen}.json" if a.gen else "probes_meta.json"), "w"), indent=1)
print(len(rows), sha)
