"""OB2 readings (notes/research/PB_OB2_design.md, sections 7-9): tests, secondary readings, planted learners, power.

    python -m wf.research.ob2.analysis run ROOT OUT_DIR        the frozen analysis of the main runs
    python -m wf.research.ob2.analysis planted ROOT OUT.json    table learners fitted to the real arms' data
    python -m wf.research.ob2.analysis power OUT.json           probability of each reading by simulation
Every contrast is paired by training seed. "difference": Holm-adjusted p < 0.05 within the four primary tests;
"no difference": the 90% interval lies inside +-0.25 nats; otherwise "not determined".
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E

SETS = ("u", "n0", "i0", "i1")
PRIMARY = {"T1": ("P", "R", "u", "positive"), "T2": ("P", "S", "u", "positive"), "T3": ("A", "S", "u", "negative"),
           "T4": ("P", "R", "n0", "positive")}
SECONDARY = {"R-S on u": ("R", "S", "u"), "P-S on n0": ("P", "S", "n0"), "A-S on n0": ("A", "S", "n0"),
             "A-R on n0": ("A", "R", "n0"), "R-S on n0": ("R", "S", "n0"), "P-R on i0": ("P", "R", "i0"),
             "P-R on i1": ("P", "R", "i1"), "A-S on i1": ("A", "S", "i1"), "T-S on u": ("T", "S", "u"),
             "T-S on n0": ("T", "S", "n0"), "T-S on i0": ("T", "S", "i0"), "T-S on i1": ("T", "S", "i1"),
             "P-R on u minus n0": ("P", "R", "u-n0")}
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def paired(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None}
    m, se = d.mean(), max(d.std(ddof=1) / math.sqrt(n), 1e-12)
    q95, q90 = stats.t.ppf([0.975, 0.95], n - 1)
    return {"n": n, "mean": float(m), "sd": float(d.std(ddof=1)), "ci95": [float(m - q95 * se), float(m + q95 * se)],
            "ci90": [float(m - q90 * se), float(m + q90 * se)], "p": float(2 * stats.t.sf(abs(m / se), n - 1)),
            "positive_seeds": int((d > 0).sum())}


def reading(r, p_adj, margin=C.MARGIN):
    if r["n"] < 2:
        return "not determined"
    if p_adj < 0.05:
        return "difference: " + ("positive" if r["mean"] > 0 else "negative")
    return "no difference" if max(abs(r["ci90"][0]), abs(r["ci90"][1])) < margin else "not determined"


def effects(rows) -> dict:
    """Per class: mean aligned-minus-swapped log-odds (and probability) shift over items, and the neutral level."""
    L = {}
    for r in rows:
        L.setdefault(r["set"], {}).setdefault(r["item"], {})[r["role"]] = r["s"] - r["f"]
    out = {}
    for s, it in L.items():
        al, sw = (np.array([v[k] for v in it.values()]) for k in ("aligned", "swapped"))
        out[s] = {"shift": float((al - sw).mean()), "prob_shift": float((sig(al) - sig(sw)).mean())}
        if all("neutral" in v for v in it.values()):
            ne = np.array([v["neutral"] for v in it.values()])
            out[s].update({"level": float(ne.mean()), "prob": float(sig(ne).mean()), "al_ne": float((al - ne).mean()),
                           "prob_aligned": float(sig(al).mean()), "prob_swapped": float(sig(sw).mean())})
    if "u" in out and "n0" in out:
        out["u-n0"] = {k: out["u"][k] - out["n0"][k] for k in ("shift", "prob_shift")}
    return out


def tests(table: dict, key="shift") -> dict:
    """table: {seed: {arm: {set: {key: value}}}}."""
    def con(a, b, s):
        return paired([v[a][s][key] - v[b][s][key] for _, v in sorted(table.items()) if a in v and b in v])
    out = {"primary": {}, "secondary": {}}
    rs = {t: con(a, b, s) for t, (a, b, s, _) in PRIMARY.items()}
    adj = holm([rs[t].get("p", 1.0) for t in PRIMARY])
    for (t, (a, b, s, pred)), pa in zip(PRIMARY.items(), adj):
        rd = reading(rs[t], pa)
        out["primary"][t] = {"contrast": f"{a} - {b} on {s}", "predicted": pred, **rs[t], "p_holm": float(pa), "reading": rd,
                             "held": rd == f"difference: {pred}"}
    for n, (a, b, s) in SECONDARY.items():
        r = con(a, b, s)
        if r["n"]:
            out["secondary"][n] = {**r, "reading_unadjusted": reading(r, r.get("p", 1.0))}
    return out


def exact_table(items) -> dict:
    u = [(i["p"], len(i["unseen"])) for i in items if i["set"] == "u"]
    out = {}
    for a in C.ARMS:
        v = {r: np.array([D.exact_success(a, p, K, r) for p, K in u]) for r in D.ROLES}
        lo = {r: np.log(x / (1 - x)) for r, x in v.items()}
        out[a] = {"excess": float((lo["aligned"] - lo["swapped"]).mean()), "prob_shift": float((v["aligned"] - v["swapped"]).mean()),
                  **{f"prob_{r}": float(x.mean()) for r, x in v.items()}}
    return out


def read(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def cmd_run(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    items = E.load(root / "data" / "eval.jsonl.gz"); ex = exact_table(items)
    table, half, stage1, gates, info = {}, {}, {}, {}, {}
    for s in C.MAIN_SEEDS:
        d = root / "main" / f"seed{s}"
        if not (d / "DONE").exists():
            continue
        m = json.load(open(d / "meta.json"))
        table[s] = {a: effects(read(d / f"{a}_eval.jsonl.gz")) for a in m["arms"]}
        half[s] = {a: effects(read(d / f"{a}_half.jsonl.gz")) for a in m["arms"]}
        stage1[s] = effects(read(d / "stage1_eval.jsonl.gz"))
        gates[s] = {a: r["gate"] for a, r in m["runs"].items()}
        info[s] = {"gpu": m["gpu"], "job": m["job"], "sec": m["sec"], "straddle": m["straddle"]}
    res = {"exact": ex, "seeds": sorted(table), "info": info, "gates": gates, "effects": table, "stage1": stage1,
           "nats": tests(table), "probability": tests(table, "prob_shift"), "half_way": tests(half)}
    arms = sorted({a for v in table.values() for a in v})
    res["competent"] = {a: [sum(g[a]["competent"] for g in gates.values() if a in g), sum(a in g for g in gates.values())]
                        for a in arms + ["stage1"]}
    res["competence_condition_S"] = res["competent"].get("S", [0, 1])[0] * 2 >= max(1, res["competent"].get("S", [0, 1])[1])
    # the learned fraction: contrast over its exact value
    res["learned_fraction"] = {}
    for t, (a, b) in {"T1": ("P", "R"), "T2": ("P", "S"), "T3": ("A", "S")}.items():
        r = res["nats"]["primary"][t]; e = ex[a]["excess"] - ex[b]["excess"]
        if r["n"] >= 2:
            res["learned_fraction"][t] = {"exact": e, "fraction": r["mean"] / e, "ci95": sorted(x / e for x in r["ci95"])}
    # sensitivity: seeds whose S, P, A and R runs are all competent
    ok = {s: v for s, v in table.items() if all(gates[s][a]["competent"] for a in C.CORE_ARMS)}
    res["all_competent_seeds"] = sorted(ok); res["nats_all_competent"] = tests(ok) if len(ok) >= 2 else None
    res["base"] = effects(read(root / "main" / f"seed{C.KEEP_SEED}" / "base_eval.jsonl.gz")) \
        if (root / "main" / f"seed{C.KEEP_SEED}" / "base_eval.jsonl.gz").exists() else None
    (out / "PB_OB2_metrics.json").write_text(json.dumps(res, indent=1))
    L = ["# PB-OB2 analysis", "", f"Complete seeds: {res['seeds']}. Competent runs: {res['competent']}.", "",
         "| test | contrast | mean (nats) | 95% interval | positive seeds | Holm p | reading | predicted |", "|---|---|---|---|---|---|---|---|"]
    for t, r in res["nats"]["primary"].items():
        if r["n"] >= 2:
            L.append(f"| {t} | {r['contrast']} | {r['mean']:+.3f} | {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f} | "
                     f"{r['positive_seeds']}/{r['n']} | {r['p_holm']:.2g} | {r['reading']} | {r['predicted']} |")
    L += ["", "| arm | class | shift (nats) | SD over seeds | probability shift | neutral probability | exact shift |", "|---|---|---|---|---|---|---|"]
    for a in ["stage1"] + arms:
        for s in SETS:
            v = [(stage1[k] if a == "stage1" else table[k][a])[s] for k in table if a == "stage1" or a in table[k]]
            if v:
                sh = [x["shift"] for x in v]
                e = 0.0 if (s != "u" or a == "stage1") else ex[a]["excess"]
                L.append(f"| {a} | {s} | {np.mean(sh):+.3f} | {np.std(sh, ddof=1) if len(sh) > 1 else 0:.3f} | "
                         f"{np.mean([x['prob_shift'] for x in v]):+.4f} | {np.mean([x['prob'] for x in v]):.3f} | {e:+.2f} |")
    (out / "PB_OB2_report.md").write_text("\n".join(L) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("PB_OB2_metrics.json", "PB_OB2_report.md")))
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ planted learners

def relation(line, x, unseen):
    return "neutral" if line is None else "names X" if line == x else "names another never-shown" if line in unseen else "names a shown one"


def fit_logit(rows, l2=1.0):
    """Ridge logistic regression on one-hot features by Newton steps. rows: [(feature names, y, count)]."""
    names = sorted({f for r in rows for f in r[0]}); ix = {f: i for i, f in enumerate(names)}
    X = np.zeros((len(rows), len(names))); y = np.array([r[1] for r in rows], float); n = np.array([r[2] for r in rows], float)
    for k, r in enumerate(rows):
        for f in r[0]:
            X[k, ix[f]] = 1
    b = np.zeros(len(names))
    for _ in range(60):
        p = sig(X @ b); g = X.T @ (n * (y - p)) - l2 * b; H = (X * (n * p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(b))
        st = np.linalg.solve(H, g); b += st
        if np.abs(st).max() < 1e-8:
            break
    return lambda feats: float(sum(b[ix[f]] for f in feats if f in ix))


LEARNERS = {   # feature sets: what each learner can express
    "full table (reads the log; separate line effect per state)": lambda c, st, hit, rel, pb: [f"{c}|{st}|{hit}|{rel}|{pb}"],
    "additive (reads the log; ONE line effect shared by all states)": lambda c, st, hit, rel, pb: [f"{c}|{st}|{hit}|{pb}", f"line:{rel}"],
    "line-blind (reads the log, ignores the line)": lambda c, st, hit, rel, pb: [f"{c}|{st}|{hit}|{pb}"],
    "base-rate (cannot read the log; line effect only)": lambda c, st, hit, rel, pb: [f"{st}", f"line:{rel}"],
}


def cmd_planted(root: Path, out: Path):
    import collections
    items = E.load(root / "data" / "eval.jsonl.gz"); res = {}
    pb = lambda e, x: int(e["p"] > 0.25) if e["cls"] == "unseen" and x in e["unseen"] else 0
    feats = lambda e, x, line: (e["cls"], "never" if x in e["unseen"] else "shown", e["cls"] == "object" and x == e["front_obj"],
                                relation(line, x, e["unseen"]), pb(e, x))
    tabs = {n: {} for n in LEARNERS}
    for s in C.MAIN_SEEDS:
        f = root / "data" / f"seed{s}_arms.jsonl.gz"
        if not f.exists():
            continue
        eps = E.load(f)
        for a in C.ARMS:
            cnt = collections.Counter()
            for e in eps:
                v = D.apply_arm(e, a); cnt[(feats(e, v["target"], v["line"]), v["success"])] += 1
            for n, fn in LEARNERS.items():
                g = fit_logit([(fn(*k), y, c) for (k, y), c in cnt.items()])
                eff = {}
                for st in SETS:
                    its = [i for i in items if i["set"] == st]
                    eff[st] = {"shift": float(np.mean([g(fn(*feats(i, i["x"], i["x"]))) - g(fn(*feats(i, i["x"], i["z"]))) for i in its]))}
                eff["u-n0"] = {"shift": eff["u"]["shift"] - eff["n0"]["shift"]}
                tabs[n].setdefault(s, {})[a] = eff
    for n, t in tabs.items():
        r = tests(t)
        res[n] = {"primary": {k: {q: v.get(q) for q in ("contrast", "mean", "sd", "p_holm", "reading")} for k, v in r["primary"].items()},
                  "arm means": {a: {st: round(float(np.mean([v[a][st]["shift"] for v in t.values()])), 3) for st in SETS} for a in C.ARMS}}
    res["exact"] = exact_table(items)
    out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ power

def cmd_power(out: Path, sims=2000):
    rng = np.random.default_rng(20261215); res = []
    ex = {"S": 0.0, "P": 1.80, "A": -1.92, "R": 0.0}                 # exact excess on the evaluation's uncertain items
    for name, su, sn in (("like DR3 (0.18 uncertain, 0.60 settled)", 0.18, 0.60), ("like B2 (0.45, 0.60)", 0.45, 0.60),
                         ("pessimistic (1.0, 1.0)", 1.0, 1.0)):
        for n in (4, 6, 8, 10, 12):
            for f in (0.0, 0.3, 0.6, 0.9):
                for kap in (0.0, 0.25, 0.5):
                    if f == 0 and kap:
                        continue
                    hit = dict.fromkeys(["T1 positive", "T2 positive", "T3 negative", "T4 positive", "T4 no difference", "any wrong sign"], 0)
                    for _ in range(sims):
                        t = {}
                        for s in range(n):
                            z = {a: rng.normal(0, 1, 2) for a in ex}
                            t[s] = {a: {"u": {"shift": f * ex[a] + su / math.sqrt(2) * z[a][0]},
                                        "n0": {"shift": kap * f * ex[a] + sn / math.sqrt(2) * z[a][1]}} for a in ex}
                        rs = [paired([t[s][a][c]["shift"] - t[s][b][c]["shift"] for s in t]) for a, b, c, _ in PRIMARY.values()]
                        rd = [reading(r, p) for r, p in zip(rs, holm([r["p"] for r in rs]))]
                        hit["T1 positive"] += rd[0] == "difference: positive"; hit["T2 positive"] += rd[1] == "difference: positive"
                        hit["T3 negative"] += rd[2] == "difference: negative"; hit["T4 positive"] += rd[3] == "difference: positive"
                        hit["T4 no difference"] += rd[3] == "no difference"
                        hit["any wrong sign"] += rd[0].endswith("negative") or rd[1].endswith("negative") or \
                            rd[2].endswith("positive") or rd[3].endswith("negative")
                    res.append({"spread": name, "seeds": n, "learned_fraction": f, "settled_leak": kap,
                                **{k: round(v / sims, 3) for k, v in hit.items()}})
    out.write_text(json.dumps(res, indent=1))
    for r in res:
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "planted", "power")); ap.add_argument("args", nargs="+", type=Path)
    a = ap.parse_args()
    {"run": cmd_run, "planted": cmd_planted, "power": cmd_power}[a.cmd](*a.args)
