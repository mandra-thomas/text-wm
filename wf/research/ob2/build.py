"""OB2 CPU stage: items, base episodes of every seed, and the CPU gate (matching, references, support, planted learners).

    python -m wf.research.ob2.build data ROOT --seeds 31 32 ... --workers 24
    python -m wf.research.ob2.build gate ROOT --seeds 41 ... 
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E

CHUNK = 500


def _job(a):
    kind, seed, w, nw, n, neutral = a
    return E.build_episodes(kind, seed, n, neutral, k0=w, k_step=nw)[0]


def _items(a):
    return E.build_items(*a)


def cmd_data(root: Path, seeds, workers):
    (root / "data").mkdir(parents=True, exist_ok=True)
    shas = {}
    n1 = {s: (max(r["n1"] for r in C.RECIPES.values()) if s in C.CAL_SEEDS else C.RECIPES["R1"]["n1"]) for s in seeds}
    with ProcessPoolExecutor(workers) as ex:
        its = {k: ex.submit(_items, (k, 0, n)) for k, n in (("practice", C.N_PRACTICE_LOGS), ("eval", C.N_EVAL_LOGS))
               if not (root / "data" / f"{k}.jsonl.gz").exists()}
        for s in seeds:
            for kind, n, neu in (("stage1", n1[s], 1.0), ("arms", C.RECIPES["R1"]["n2"], C.NEUTRAL_SHARE)):
                f = root / "data" / f"seed{s}_{kind}.jsonl.gz"
                if f.exists():
                    continue
                t = time.time(); nc = n // CHUNK            # nc fixed interleaved world streams: independent of `workers`
                recs = [r for part in ex.map(_job, [(kind, s, w, nc, CHUNK, neu) for w in range(nc)]) for r in part]
                recs = [recs[i] for i in np.random.default_rng([s, 7]).permutation(len(recs))]   # streams mixed
                tmp = f.with_suffix(".part"); sha = E.dump(tmp, recs); os.replace(tmp, f)
                f.with_suffix(".sha").write_text(json.dumps({"sha256": sha, "n": len(recs), "seed": s, "kind": kind}))
                print(f.name, len(recs), f"{time.time() - t:.0f}s", f.stat().st_size, flush=True)
        for k, fu in its.items():
            tmp = root / "data" / f"{k}.part"; sha = E.dump(tmp, fu.result()); os.replace(tmp, root / "data" / f"{k}.jsonl.gz")
            (root / "data" / f"{k}.sha").write_text(json.dumps({"sha256": sha, "n": len(fu.result())}))
            print(k, sha, flush=True)


def z2(a, b):
    """Paired difference of two 0/1 vectors: (difference, z)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0
    return float(d.mean()), float(d.mean() / se) if se > 0 else 0.0


def check_seed(root: Path, seed: int) -> dict:
    eps = E.load(root / "data" / f"seed{seed}_arms.jsonl.gz")
    v = {a: [D.apply_arm(e, a) for e in eps] for a in C.ARMS}
    fails, out = [], {"n": len(eps)}
    # 1. identical histories: apart from the task line (R, T) and the final action and reply, the texts are identical
    for e, *vs in zip(eps[:2000], *(v[a] for a in C.ARMS)):
        base = D.render(e, None)[0]
        for a, x in zip(C.ARMS, vs):
            full = D.render(e, **x)[0]
            want = base.replace("Task: explore the room.\n", "Task: explore the room.\n" if x["line"] is None else f"Task: pick up the {x['line']}.\n")
            if not full.startswith(want + f"> pick up the {x['target']}\n") or (x["success"] and x["target"] != e["front_obj"]):
                fails.append(f"history differs in arm {a}"); break
    # 2. visible action frequencies, overall and within cells of (front class, never-shown count, line type)
    cell = [(e["cls"], len(e["unseen"]), "neutral" if e["goal"] is None else "goal never shown" if e["goal"] in e["unseen"] else "goal shown")
            for e in eps]
    cells = {"all": np.ones(len(eps), bool)}
    for c in sorted(set(cell)):
        cells["/".join(map(str, c))] = np.array([x == c for x in cell])
    pb = np.array([-1 if e["cls"] != "unseen" else int(np.digitize(e["p"], [0.17, 0.19, 0.3])) for e in eps])
    for b in range(4):
        cells[f"p bin {b}"] = pb == b
    worst, freq = 0.0, {}
    for a in C.ARMS:
        st = {"takes the line's object": [x["line"] is not None and x["target"] == x["line"] for x in v[a]],
              "takes a never-shown object": [x["target"] in e["unseen"] for x, e in zip(v[a], eps)],
              "line is neutral": [x["line"] is None for x in v[a]],
              "line names a never-shown object": [x["line"] in e["unseen"] for x, e in zip(v[a], eps)]}
        freq[a] = {k: float(np.mean(q)) for k, q in st.items()}
        freq[a]["success rate"] = float(np.mean([x["success"] for x in v[a]]))
        st0 = {"takes the line's object": [x["line"] is not None and x["target"] == x["line"] for x in v["S"]],
               "takes a never-shown object": [x["target"] in e["unseen"] for x, e in zip(v["S"], eps)],
               "line is neutral": [x["line"] is None for x in v["S"]],
               "line names a never-shown object": [x["line"] in e["unseen"] for x, e in zip(v["S"], eps)]}
        for k in st:
            for cn, m in cells.items():
                if a == "R" and cn.split("/")[-1].startswith(("goal", "neutral")):
                    continue                              # R's line is an independent draw: cells defined by S's line do not apply
                if m.sum() < 200:
                    continue
                d, z = z2(np.array(st[k])[m], np.array(st0[k])[m]); worst = max(worst, abs(z))
                if abs(z) > 4.5 and abs(d) > 0.01:
                    fails.append(f"arm {a}: {k} in {cn}: {d:+.4f} (z {z:.1f})")
    out["frequencies"], out["largest_z"] = freq, round(worst, 2)
    # 3. outcomes against the exact references, in the coupled cases (uncertain front, the line names a never-shown object)
    out["coupling"] = {}
    for a in C.ARMS:
        r = {}
        for rel in ("aligned", "swapped"):
            o, e_ = [], []
            for x, e in zip(v[a], eps):
                if e["cls"] == "unseen" and x["line"] in e["unseen"] and x["target"] in e["unseen"] and \
                        (x["target"] == x["line"]) == (rel == "aligned"):
                    o.append(x["success"]); e_.append(D.exact_success(a, e["p"], len(e["unseen"]), rel))
            o, e_ = np.array(o, float), np.array(e_); se = math.sqrt((e_ * (1 - e_)).sum()) / len(o)
            r[rel] = {"n": len(o), "observed": float(o.mean()), "exact": float(e_.mean()), "z": float((o.mean() - e_.mean()) / se)}
            if abs(r[rel]["z"]) > 4:
                fails.append(f"arm {a}: outcome rate ({rel}) {o.mean():.3f} against exact {e_.mean():.3f}")
        out["coupling"][a] = r
    if [x["success"] for x in v["R"]] != [x["success"] for x in v["P"]]:
        fails.append("R's outcomes are not P's")
    # 4. support of the settled cases
    c = collections.Counter()
    for e, x in zip(eps, v["P"]):
        c[(e["cls"], "X never shown" if x["target"] in e["unseen"] else "X shown",
           "line names X" if x["target"] == x["line"] else "other line", "success" if x["success"] else "failure")] += 1
    out["support_P"] = {" / ".join(k): n for k, n in sorted(c.items())}
    if c[("empty", "X never shown", "line names X", "failure")] < 200 or c[("empty", "X never shown", "line names X", "success")]:
        fails.append("settled failures under the aligned line are too rare, or one succeeded")
    out["fails"], out["pass"] = fails, not fails
    return {"seed": seed, **out}


def cmd_gate(root: Path, seeds, workers):
    (root / "gates").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(check_seed, [root] * len(seeds), seeds))
    ids = collections.Counter(i["item"] for k in ("practice", "eval") for i in E.load(root / "data" / f"{k}.jsonl.gz"))
    g = {"seeds": res, "items": len(ids), "duplicate_items": sum(v > 1 for v in ids.values()),
         "pass": all(r["pass"] for r in res) and set(seeds) >= set(C.MAIN_SEEDS) and max(ids.values()) == 1}
    t = root / "gates" / "cpu_gate.tmp"; t.write_text(json.dumps(g, indent=1)); os.replace(t, root / "gates" / "cpu_gate.json")
    print(json.dumps({"pass": g["pass"], "fails": [r["fails"] for r in res], "largest z": [r["largest_z"] for r in res]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "gate")); ap.add_argument("root", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    {"data": cmd_data, "gate": cmd_gate}[a.cmd](a.root, a.seeds, a.workers)
