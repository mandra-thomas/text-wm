"""Build the W5 deployment probe sets (design section 4) with exact references.

    python scripts/research/W5_build_probes.py OUT_DIR [--gen LR9] [--n 500] [--seed 2027]
Writes OUT_DIR/w5_probes_<gen>.jsonl and OUT_DIR/w5_probes_meta_<gen>.json (SHA-256, counts).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w5 import probes as PB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--gen", default="LR9"); ap.add_argument("--n", type=int, default=500)
ap.add_argument("--seed", type=int, default=PB.PROBE_SEED)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t = time.time()
rows = PB.build_all(a.gen, a.n, a.seed)
p = out / f"w5_probes_{a.gen}.jsonl"
with open(p, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, sort_keys=True) + "\n")
sha = hashlib.sha256(p.read_bytes()).hexdigest()
meta = {"n_per_set": a.n, "sets": list(PB.DEP_SETS), "seed": a.seed, "gen": a.gen, "n": len(rows), "sha256": sha,
        "sec": round(time.time() - t, 1)}
json.dump(meta, open(out / f"w5_probes_meta_{a.gen}.json", "w"), indent=1)
print(json.dumps(meta))
