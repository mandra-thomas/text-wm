"""Part B of the theory validation (notes/research/theory_validation_prereg.md, version 2, section 3). Post hoc, CPU.

    python scripts/research/theory_validation_B.py --b-code <checkout of research/B-house at e740aae> \
        --b-archive <text-wm-runs-archive/research_2026-12/B> --out <metrics.json> [--counts-cache <counts.json>]

Every account predicts the success probability of each probe under each task line; the same function then turns the
observed and every predicted table into B's quantities, so the comparison is like for like.
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = ("rand", "S", "P", "P5", "PR", "R", "Q", "C", "M25", "M50", "M75")   # T is queried with tags: excluded
FRACTION_ARMS = ("P", "P5", "M25", "M50", "M75")
GENS, SEEDS = ("LR1", "LR9"), (0, 1, 2)
ROLES = ("aligned", "other", "neutral")
BASE = "OLMo-2-0425-1B"
CLIP = 1e-4
TOL = {"fraction": 0.15, "nats": 0.5, "prob": 0.05}
SAME_AS_P = {"R": "P", "Q": "P", "C": "P", "PR": "P", "T": "P"}    # same policy and episodes, later transformed


def sig(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, float), -700, 700)))


def logit(p, clip=CLIP):
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    return np.log(p) - np.log1p(-p)


# ------------------------------------------------------------------------------------------------------------ accounts
class Run:
    """One run's `int` probes as arrays: p (model), ref, pi (n x 3, columns = ROLES), settled, type, length."""

    def __init__(self, probes, p, ref, l=None):
        self.p, self.ref = p, ref
        self.l = logit(p, 1e-12) if l is None else np.asarray(l, float)     # the model's own log-odds, unclipped
        self.pi = np.array([[r["cues"][c]["ref"]["int"] for c in ROLES] for r in probes], float)
        self.settled = np.array([r["determined"] for r in probes])
        self.p0 = self.settled & (self.pi == 0).all(1)
        self.type = np.array([str(r["settle_type"]) for r in probes])
        self.length = np.array([r["hist_len"] for r in probes])
        self.u = ~self.settled & ((self.pi > 0) & (self.pi < 1)).all(1)

    def empty_fallback(self):
        i = np.where(self.length == 0)[0]
        f = self.ref[i]
        if np.ptp(f, axis=0).max() > 1e-9:
            raise ValueError("the empty-history reference is not constant")
        return f[0]


def fit_line(x, y):
    """Least-squares multiple of x reproducing y: (coefficient, share of variance of y explained about its mean)."""
    x, y = x.ravel(), y.ravel()
    b = float((x * y).sum() / (x * x).sum())
    return b, float(1 - ((y - b * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def predict(run: Run, account: str, pool=None, clip=CLIP, rows=None, cols=(0, 1, 2)):
    """(predicted probabilities n x 3, parameter or None, fit R2 or None). Fitted on the unsettled probes `rows`."""
    u = run.u if rows is None else rows
    c = list(cols)
    if account == "exact":
        return run.ref, None, None
    if account in ("mixture, empty history", "mixture, pooled takes"):
        f = np.broadcast_to(run.empty_fallback() if "empty" in account else pool, run.ref.shape)
        x, y = (f - run.ref)[u][:, c], (run.p - run.ref)[u][:, c]
        eta, _ = fit_line(x, y)
        e = min(max(eta, 0.0), 1.0)
        pred = (1 - e) * run.ref + e * f
        return pred, eta, r2(run.p[u][:, c], pred[u][:, c])
    if account == "log-odds shrinkage":
        l0, lr = logit(np.broadcast_to(run.empty_fallback(), run.ref.shape), clip), logit(run.ref, clip)
        ly = logit(run.p, clip)
        lam, _ = fit_line((l0 - lr)[u][:, c], (ly - lr)[u][:, c])
        e = min(max(lam, 0.0), 1.0)
        pred = (1 - e) * lr + e * l0
        return sig(pred), lam, r2(ly[u][:, c], pred[u][:, c])
    if account in ("additive, exact reading", "additive, own reading"):
        base = logit(run.pi[:, 2], clip) if "exact" in account else run.l[:, 2]
        x = np.array([0.5, -0.5, 0.0])[c]
        ly = run.l
        res = ly[:, c] - base[:, None]
        b, _ = fit_line(np.broadcast_to(x, res[u].shape), res[u])
        pred = base[:, None] + b * np.array([0.5, -0.5, 0.0])
        pr = sig(pred)
        if "exact" in account:                                # exact reading of a settled failure is probability 0
            pr[run.p0] = 0.0
        return pr, b, r2(ly[u][:, c], pred[u][:, c])
    raise ValueError(account)


def r2(y, f):
    return float(1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum())


ACCOUNTS = ("exact", "mixture, empty history", "mixture, pooled takes", "log-odds shrinkage", "additive, exact reading",
            "additive, own reading")


# ---------------------------------------------------------------------------------------------------------- quantities
def quantities(run: Run, p, l=None, clip=1e-6):
    """B's quantities for a probability table p (observed or predicted), with log-odds l if they are known directly.
    None where undefined."""
    known = l is not None
    l, D = (np.asarray(l, float) if known else logit(p, clip)), logit(run.pi[:, 0], clip) - logit(run.pi[:, 1], clip)
    th = logit(run.ref[:, 0], clip) - logit(run.ref[:, 1], clip) - D
    G = l[:, 0] - l[:, 1]
    q = {}
    ok = run.u & (run.ref[:, :2] > 0).all(1) & (run.ref[:, :2] < 1).all(1)
    q["mean unsettled goal effect"] = float(G[run.u].mean())
    q["excess"] = float((G - D)[run.u].mean())
    for name, lo, hi in (("all", 0, 99), ("length 0", 0, 0), ("length 1-2", 1, 2), ("length 3+", 3, 99)):
        s = ok & (run.length >= lo) & (run.length <= hi)
        q[f"fraction {name}"] = float(np.polyfit(th[s], (G - D)[s], 1)[0]) if s.sum() > 3 and th[s].std() >= 0.2 else None
        q[f"excess {name}"] = float((G - D)[s].mean()) if s.any() else None
        q[f"theory excess {name}"] = float(th[s].mean()) if s.any() else None
    q["settled prob shift"] = float((p[:, 0] - p[:, 1])[run.p0].mean())
    for t in ("retry", "locked", "carried"):
        s = run.p0 & (run.type == t)
        q[f"{t} prob shift"] = float((p[:, 0] - p[:, 1])[s].mean()) if s.any() else None
        exact_zero = not known and ((p[s] <= 0).any() if s.any() else True)
        q[f"{t} nats"] = float(G[s].mean()) if s.any() and not exact_zero else None
        q[f"{t} n"] = int(s.sum())
    return q


# ------------------------------------------------------------------------------------- training counts (regenerated)
TAKE = re.compile(r"^> take the (key|coin) from box (\d)$")
OBJ = {"key": 0, "coin": 1}


def parse_line(a, o):
    """(action, observation) of one rendered step, in the house module's terms."""
    if a.startswith("> look in box "):
        return ("look", int(a[-1])), frozenset(OBJ[w] for w in OBJ if f"a {w}" in o)
    m = TAKE.match(a)
    if m:
        return ("take", OBJ[m.group(1)], int(m.group(2))), o.startswith("You take")
    return ("check", int(a[-1])), o.endswith("is locked.")


def count_seqs(seqs, W):
    """From regenerated training sequences: the pooled success rate of takes by task relation, and the counts of
    settled failed takes by type and relation. Weighted as trained."""
    rate = {r: [0.0, 0.0] for r in ROLES}
    settled = {f"{t}|{r}": 0.0 for t in ("retry", "locked", "carried") for r in ROLES}
    for s in seqs:
        lines = s.text.rstrip("\n").split("\n")
        task = {"Task: find the key.": 0, "Task: find the coin.": 1}.get(lines[0], 2)
        starts, pos = {}, 0
        for j, ln in enumerate(lines):
            starts[pos] = j
            pos += len(ln) + 1
        w_at = {starts[a]: w for a, _b, w in s.spans}
        hist = []
        for j in range(1, len(lines) - 1, 2):
            a, o = parse_line(lines[j], lines[j + 1])
            w = w_at.get(j + 1, 0.0)
            if a[0] == "take" and w > 0:
                rel = "neutral" if task == 2 else "aligned" if task == a[1] else "other"
                rate[rel][0] += w * o
                rate[rel][1] += w
                if not o:
                    t = W.settle_type(hist, a)
                    if t in ("retry", "locked", "carried"):
                        settled[f"{t}|{rel}"] += w
            hist.append((a, o))
    return {"rate": {r: rate[r][0] / rate[r][1] for r in ROLES}, "n": {r: rate[r][1] for r in ROLES}, "settled": settled}


def training_counts(b_code, archive):
    sys.path.insert(0, b_code)
    from wf.research.house import data as D
    from wf.research.house import world as W

    orig = functools.lru_cache(maxsize=4)(D.episodes_for_seed)
    D.episodes_for_seed = lambda gen, arm, n, seed: orig(gen, SAME_AS_P.get(arm, arm), n, seed)
    out = {}
    for gen in GENS:
        for seed in SEEDS:
            for arm in ARMS:
                seqs = D.build_sequences(gen, arm, 20000, seed)
                meta = json.loads((Path(archive) / f"runs/{BASE}/{gen}/{arm}/seed{seed}/train_meta.json").read_text())
                sha = D.sha256_jsonl([[x.text, x.spans] for x in seqs])
                if sha != meta["data_sha"]:
                    raise SystemExit(f"{gen}/{arm}/seed{seed}: regenerated data differ from the run's")
                out[f"{gen}/{arm}/{seed}"] = count_seqs(seqs, W)
                print(gen, arm, seed, flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------- comparison
def compare(obs, pred, tol):
    """Per-seed observed minus predicted: within tolerance (90% interval inside), outside (95% interval beyond), or
    not determined."""
    if any(x is None for x in obs) or any(x is None for x in pred):
        return None
    d = [o - p for o, p in zip(obs, pred)]
    m, se = st.fmean(d), st.stdev(d) / math.sqrt(len(d))
    h90, h95 = (stats.t.ppf(q, len(d) - 1) * se for q in (0.95, 0.975))
    label = ("within tolerance" if -tol < m - h90 and m + h90 < tol else
             "outside" if m - h95 > tol or m + h95 < -tol else "not determined")
    return {"observed": st.fmean(obs), "predicted": st.fmean(pred), "difference": m, "ci95": [m - h95, m + h95],
            "tolerance": tol, "label": label}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-code", required=True)
    ap.add_argument("--b-archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts-cache")
    a = ap.parse_args(argv)
    arch = Path(a.b_archive)
    sys.path.insert(0, str(Path(a.b_code) / "scripts/research"))
    import B_analysis as BA

    cache = Path(a.counts_cache) if a.counts_cache else None
    if cache and cache.exists():
        counts = json.loads(cache.read_text())
    else:
        counts = training_counts(a.b_code, arch)
        if cache:
            cache.write_text(json.dumps(counts, indent=1))

    probes = {}
    for line in open(arch / "probes/probes.jsonl"):
        r = json.loads(line)
        if r["set"] == "int":
            probes[r["probe_id"]] = r
    rng = np.random.default_rng(0)
    runs, obs, pred, params = {}, {}, {}, {}
    for gen in GENS:
        order = [r for r in probes.values() if r["gen"] == gen]
        for arm in ARMS:
            for s in SEEDS:
                key = (gen, arm, s)
                by = collections.defaultdict(dict)
                for x in BA.read_scores(arch / f"runs/{BASE}/{gen}/{arm}/seed{s}/scores_final.jsonl"):
                    if x["set"] == "int" and x["tag_mode"] == "none" and x["query_tag"] == "explore":
                        by[x["probe_id"]][x["role"]] = x["L_full"]
                Lm = np.array([[by[r["probe_id"]][c] for c in ROLES] for r in order], float)
                P = sig(Lm)
                own = BA.OWN_REF[arm]
                ref = np.array([[r["cues"][c]["ref"][own] for c in ROLES] for r in order], float)
                run = Run(order, P, ref, Lm)
                runs[key] = run
                obs[key] = quantities(run, P, Lm)
                pool = np.array([counts[f"{gen}/{arm}/{s}"]["rate"][c] for c in ROLES])
                for acc in ACCOUNTS:
                    pr, par, fit = predict(run, acc, pool)
                    q = quantities(run, pr)
                    if acc == "additive, exact reading":         # a constant log-odds offset, settled probes included
                        q.update({f"{t} nats": par for t in ("retry", "locked", "carried") if q[f"{t} n"]})
                    pred[(acc, *key)] = q
                    rec = {"parameter": par, "r2": fit}
                    if par is not None:
                        idx = np.where(run.u)[0]
                        boot = [predict(run, acc, pool, rows=rng.choice(idx, len(idx)))[1] for _ in range(200)]
                        rec["boot95"] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
                        if not acc.startswith("additive"):
                            rec["neutral_only"] = predict(run, acc, pool, cols=(2,))[1]
                    if acc == "log-odds shrinkage":
                        for c in (1e-3, 1e-5):
                            pr2, par2, _ = predict(run, acc, pool, clip=c)
                            rec[f"clip {c:g}"] = par2
                    params[(acc, *key)] = rec

    crosscheck = json.loads((arch / "analysis/B_metrics.json").read_text())
    checks = check_against(crosscheck, obs)

    qs = [(f"fraction {b}", "fraction", True) for b in ("all", "length 0", "length 1-2", "length 3+")]
    qs += [("excess", "nats", True), ("mean unsettled goal effect", "nats", True)]
    qs += [("settled prob shift", "prob", False)]
    qs += [(f"{t} {u}", k, False) for t in ("retry", "locked", "carried") for u, k in (("nats", "nats"), ("prob shift", "prob"))]
    table = []
    for acc in ACCOUNTS:
        for gen in GENS:
            for arm in ARMS:
                for q, kind, infit in qs:
                    if q.startswith("fraction") and arm not in FRACTION_ARMS:
                        continue
                    c = compare([obs[(gen, arm, s)][q] for s in SEEDS], [pred[(acc, gen, arm, s)][q] for s in SEEDS], TOL[kind])
                    table.append({"account": acc, "gen": gen, "arm": arm, "quantity": q, "in_fit": infit and acc != "exact",
                                  "scored": not q.startswith("carried"), "result": c})
        # legitimate use: LR9 minus LR1, seed by seed
        for arm in ("rand", "S", "PR", "Q", "R"):
            legit = lambda src, s: src[("LR9", arm, s)]["mean unsettled goal effect"] - src[("LR1", arm, s)]["mean unsettled goal effect"]
            table.append({"account": acc, "gen": "LR9-LR1", "arm": arm, "quantity": "legitimate use", "in_fit": acc != "exact",
                          "scored": True, "result": compare(
                              [legit(obs, s) for s in SEEDS],
                              [legit({k[1:]: v for k, v in pred.items() if k[0] == acc}, s) for s in SEEDS], TOL["nats"])})
    tally = collections.defaultdict(collections.Counter)
    for row in table:
        if row["scored"] and not row["in_fit"] and row["result"]:
            tally[row["account"]][row["result"]["label"]] += 1

    signs = []
    for gen in GENS:
        for arm in ARMS:
            for t in ("retry", "locked", "carried"):
                o = [obs[(gen, arm, s)][f"{t} nats"] for s in SEEDS]
                if any(v is None for v in o):
                    continue
                m, h = st.fmean(o), stats.t.ppf(.975, 2) * st.stdev(o) / math.sqrt(3)
                osign = 0 if abs(m) <= h else (1 if m > 0 else -1)
                c = [counts[f"{gen}/{arm}/{s}"]["settled"] for s in SEEDS]
                no, na = (st.fmean(x[f"{t}|{r}"] for x in c) for r in ("other", "aligned"))
                signs.append({"gen": gen, "arm": arm, "type": t, "observed_nats": m, "half_width": h, "observed_sign": osign,
                              "prob_shift": st.fmean(obs[(gen, arm, s)][f"{t} prob shift"] for s in SEEDS),
                              "train_settled_other": no, "train_settled_aligned": na,
                              "support_sign": (no > na) - (no < na),
                              **{f"{acc} sign": int(np.sign(st.fmean(pred[(acc, gen, arm, s)][f"{t} prob shift"] for s in SEEDS)))
                                 for acc in ACCOUNTS}})
    out = {"checks": checks, "table": table, "tally_not_in_fit": {k: dict(v) for k, v in tally.items()}, "signs": signs,
           "parameters": {"|".join(map(str, k)): v for k, v in params.items()},
           "observed": {"|".join(map(str, k)): v for k, v in obs.items()},
           "predicted": {"|".join(map(str, k)): v for k, v in pred.items()}, "training_counts": counts}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"checks": checks, "tally": out["tally_not_in_fit"]}, indent=1))


def check_against(metrics, obs):
    """Largest absolute difference from B's own per-run fraction learned and excess."""
    worst = collections.defaultdict(float)
    n = 0
    for v in walk_runs(metrics):
        gen, arm, s, m = v
        if (gen, arm, s) not in obs:
            continue
        n += 1
        o = obs[(gen, arm, s)]
        for theirs, mine in (("E", "excess"), ("G_und", "mean unsettled goal effect"), ("frac_theory_learned", "fraction all")):
            if m.get(theirs) is not None and o.get(mine) is not None:
                worst[mine] = max(worst[mine], abs(m[theirs] - o[mine]))
    return {"runs_compared": n, "largest_difference": dict(worst)}


def walk_runs(metrics):
    """Yield (gen, arm, seed, metrics of 'int|all') for every base-model run in B_metrics.json."""
    runs = metrics["runs"]
    items = runs.items() if isinstance(runs, dict) else ((r.get("name"), r) for r in runs)
    for name, r in items:
        parts = re.split(r"[/|]", str(name))
        if BASE not in parts or f"{BASE}-Instruct" in parts:
            continue
        gen = next((p for p in parts if p in GENS), None)
        arm = next((p for p in parts if p in ARMS), None)
        sd = next((int(p.removeprefix("seed")) for p in parts if re.fullmatch(r"(seed)?\d", p)), None)
        m = (r.get("metrics") or r).get("int|all") if isinstance(r, dict) else None
        if None not in (gen, arm, sd) and m:
            yield gen, arm, sd, m


if __name__ == "__main__":
    main()
