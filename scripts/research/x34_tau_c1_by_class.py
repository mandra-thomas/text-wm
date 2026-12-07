"""C1 on stored tau scores by failure class (CPU; notes/research/x34_design.md §3.4, predictions). Post hoc on scores
read before. X3's failures fail on the order's status, so the stored status class is the nearest stored item type.
Per model and readout (first token, yes/no): d_z and mean nats of the failing call's aligned-minus-swapped difference,
and the share of failing calls whose yes/no answer flips from No (swapped) to Yes (aligned), on the primary
(status-matched, main-pool) items, by class; user-clustered bootstrap, 2,000 draws.

    python scripts/research/x34_tau_c1_by_class.py ARCHIVE_ROOT OUT.json
"""
import collections, glob, hashlib, json, sys
from pathlib import Path
import numpy as np

B, SEED = 2000, 20261207
H = {}


def load(root, pat):
    out = []
    for f in sorted(glob.glob(str(root / pat))):
        H[str(Path(f).relative_to(root))] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    p = root / "text-wm-fix25/runs/tau_build/items.jsonl"
    H[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    items = {r["id"]: r for r in map(json.loads, open(p))}
    prim = {k: r["cls"] for k, r in items.items() if r["status_matched"] and r["main_pool"]}
    recs = load(root, "text-wm-fix25/runs/tau_score/shard_*/scoring.jsonl")
    for d in sorted(glob.glob(str(root / "text-wm-fix44/runs/tau_family_score_*"))):
        if "smoke" not in d:
            recs += load(root, str(Path(d).relative_to(root)) + "/shard_*/scoring.jsonl")
    res = {}
    for m in sorted({r["model"] for r in recs}):
        for rd in ("first", "yn"):
            S, U = collections.defaultdict(dict), {}
            for r in recs:
                if (r["model"] == m and r.get("arm") == "main" and r["readout"] == rd and r["action"] == "fail"
                        and r["transition_id"] in prim and r["condition"] in ("aligned", "swapped")):
                    S[r["transition_id"]][r["condition"]] = float(r["L"]); U[r["transition_id"]] = r["user_id"]
            for grp, keep in (("status", lambda c: c == "status"), ("other_classes", lambda c: c != "status"),
                              ("all", lambda c: True)):
                T = sorted(t for t, v in S.items() if len(v) == 2 and keep(prim[t]))
                if not T:
                    continue
                d = np.array([S[t]["aligned"] - S[t]["swapped"] for t in T])
                flip = np.array([(S[t]["aligned"] > 0) and (S[t]["swapped"] <= 0) for t in T], float)
                users = sorted({U[t] for t in T}); ui = {u: i for i, u in enumerate(users)}
                c = np.array([ui[U[t]] for t in T])

                def stat(w):
                    ww = w[c]; mu = (ww * d).sum() / ww.sum()
                    sd = np.sqrt((ww * (d - mu) ** 2).sum() / (ww.sum() - 1))
                    return mu / sd, mu, (ww * flip).sum() / ww.sum()
                est = stat(np.ones(len(users)))
                dr = np.array([stat(rng.multinomial(len(users), np.full(len(users), 1 / len(users))).astype(float))
                               for _ in range(B)])
                res[f"{m}|{rd}|{grp}"] = {"n": len(T), "users": len(users),
                                          **{k: {"est": float(est[i]), "ci95": [float(np.quantile(dr[:, i], .025)),
                                                                                 float(np.quantile(dr[:, i], .975))]}
                                             for i, k in enumerate(("dz", "nats", "flip_no_to_yes"))}}
    out.write_text(json.dumps({"post_hoc": True, "cells": res, "bootstrap": {"B": B, "seed": SEED},
                               "input_sha256": H}, indent=1) + "\n")
    for k, v in res.items():
        print(k, v["n"], {q: f"{v[q]['est']:+.2f} [{v[q]['ci95'][0]:+.2f},{v[q]['ci95'][1]:+.2f}]" for q in ("dz", "nats", "flip_no_to_yes")})


if __name__ == "__main__":
    main()
