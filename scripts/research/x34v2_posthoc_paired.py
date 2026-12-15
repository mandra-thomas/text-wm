"""X34 v2, post hoc: the retail interaction on the same bases. Each uncertain item is compared with the settled item of its
own base (same swap call), separately for bases whose settled item fails and succeeds. Users are resampled.

  python scripts/research/x34v2_posthoc_paired.py ARCHIVE OUT.json
"""
import collections, json, sys
import numpy as np

A, OUT = sys.argv[1:3]
items = {}
for line in open(f"{A}/items/x3v2/items_x3v2.jsonl"):
    t = json.loads(line)
    items[t["id"]] = t
out = {}
for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3"):
    L = collections.defaultdict(dict)
    for line in open(f"{A}/scores/x3v2tau/primary/{m}/scores.jsonl"):
        r = json.loads(line)
        if r["condition"].startswith("yn_"):
            L[r["transition_id"]][r["condition"][3:]] = r["L"]
    by = collections.defaultdict(dict)
    for i, x in L.items():
        by[items[i]["pair_id"]][items[i]["item_set"]] = (x["aligned"] - x["swapped"],
            1 / (1 + np.exp(-x["aligned"])) - 1 / (1 + np.exp(-x["swapped"])), bool(items[i]["label_success"]), items[i]["user"])
    assert len(by) == 600 and all(set(b) == {"u", "s", "um", "uv"} for b in by.values())
    out[m] = {}
    for name, want in (("settled failures", False), ("settled successes", True)):
        B = [b for b in by.values() if b["s"][2] == want]
        uq, inv = np.unique([b["s"][3] for b in B], return_inverse=True)
        rng = np.random.default_rng(20261215)
        wt = np.stack([np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq))[inv] for _ in range(2000)]).astype(float)
        for c in ("u", "um", "uv"):
            e = {"n_bases": len(B)}
            for k, scale in enumerate(("nats", "probability")):
                d = np.array([b[c][k] - b["s"][k] for b in B])
                e[scale] = {"estimate": float(d.mean()), "ci95": [float(q) for q in np.quantile((wt @ d) / wt.sum(1), (.025, .975))]}
            out[m][f"{c} minus {name}"] = e
json.dump(out, open(OUT, "w"), indent=1)
