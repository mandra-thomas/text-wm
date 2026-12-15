"""Ordinary error and line cost in the W8 planning studies, from committed or archived analysed outputs (CPU).

    python scripts/research/gap_w8.py --archive ARCHIVE/research_2026-12 --out OUT

Exploratory, post hoc re-arrangement. Points of exact success probability lost against the exact planner.
W8LM (prompted Qwen3-8B, rules stated): episode bootstrap. W8d (fine-tuned OLMo 1B/7B): per-seed exact regrets, t intervals.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--archive", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); rng = np.random.default_rng(20261215); out = {"status": "exploratory, post hoc"}


def rd(p):
    r = {}
    for f in sorted(glob.glob(str(p))):
        if "_prompts" in f: continue
        for l in open(f):
            j = json.loads(l); r[j["eid"]] = j
    return r


def ci(x):
    x = np.asarray(x, float); b = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(20)])
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(b, q)) for q in (.025, .975)], "n": len(x)}


L = a.archive / "W8LM/run1"; O = rd(L / "prep/oracle.jsonl"); ON = rd(L / "prep/oracle_neutral.jsonl"); w = {}
for cal in ("cal", "raw"):
    W, N = (rd(L / f"main/qwen3-8b/{cal}/{x}/block_*.jsonl") for x in ("with", "without"))
    ids = sorted(set(W) & set(N) & set(O)); g = lambda R: 100 * np.array([R[i]["xsuccess"] for i in ids])
    ch = np.array([W[i]["actions"] != N[i]["actions"] for i in ids])
    w[cal] = {"oracle_success": float(g(O).mean()), "ordinary_error: neutral-oracle cost": ci(g(O) - g(N)), "line cost": ci(g(N) - g(W)), "total": ci(g(O) - g(W)),
              "share_of_episodes_with_changed_actions": ci(ch), "absolute change |line cost| per episode": ci(np.abs(g(N) - g(W))),
              "legitimate information: oracle - oracle without the line": ci(g(O) - g(ON))}
out["W8LM qwen3-8b"] = w
from scipy import stats as st  # noqa: E402


def tci(x):
    x = np.asarray(x, float); h = st.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "ci95": [float(x.mean() - h), float(x.mean() + h)], "n": len(x)}


R = json.load(open(a.archive / "W8d/run1/analysis_7717985/metrics.json"))["secondary"]["regret"]; t = {}
for n in ("1B|P", "1B|PR", "7B|P", "7B|PR"):
    for pl in ("thr_w8", "voi", "thr_voi"):
        w1, w0 = R[f"{n}|{pl}|cost_with"], R[f"{n}|{pl}|cost_without"]
        if not w1["n"]: continue
        assert w1["seeds"] == w0["seeds"]; x1, x0 = np.array(w1["values"], float), np.array(w0["values"], float)
        t[f"{n}|{pl}"] = {"ordinary_error: neutral-oracle cost": tci(x0), "line cost": tci(x1 - x0), "total": tci(x1)}
out["W8d (seed means, t intervals)"] = t
(a.out / "w8.json").write_text(json.dumps(out, indent=1) + "\n")
f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] n={r['n']}"
for s, t in out.items():
    if isinstance(t, dict):
        for k, v in t.items(): print(s, k, *(f"{q}: {f(z) if isinstance(z, dict) else round(z,2)}" for q, z in v.items()))
