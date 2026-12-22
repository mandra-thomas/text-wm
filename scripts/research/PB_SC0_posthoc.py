"""PB_SC0: post hoc carry-over regression on PB_SC's stored per-run logits (notes/research/PB_SC0_posthoc.md, section 1).

    python scripts/research/PB_SC0_posthoc.py --archive ARCHIVE/research_2026-12/PB_SC/out --out notes/research/PB_SC0_analysis

Post hoc; reads the archive only. numpy only. Writes metrics.json, report.md and SHA256SUMS to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pb_sc import cells as Z  # noqa: E402
from wf.research.pb_sc import coarse as C  # noqa: E402

SEEDS = Z.SEEDS
N_BOOT = 10_000
MIN_SEEDS = 6
CLIP = 1e-4
GOALFREE = ("hist5", "hist10", "hist25", "hist50", "rand25", "rand50", "diverse")
GF_MEAN = ("hist5", "hist10", "hist25", "hist50", "rand25", "rand50")
FAMILIES = {  # factor families for descriptive per-family slopes; ref (or E80000 / N320000) anchors the shared level
    "episodes, 2,000 steps": ["N2500", "N5000", "N10000", "ref", "N40000", "N80000", "N160000", "N320000"],
    "episodes, passes fixed": ["E2500", "E5000", "E10000", "ref", "E40000", "E80000", "E160000", "E320000"],
    "steps, 20,000 episodes": ["T500", "ref", "T8000", "T32000"],
    "steps, 320,000 episodes": ["N320000T500", "N320000", "N320000T8000", "E320000"],
    "privileged share": ["share1", "share2", "share5", "share10", "share25", "share50", "ref"],
    "privileged share, 80,000 / 8,000": ["share1big", "share5big", "share10big", "share25big", "E80000"],
    "goal-free or random episodes": ["ref", "hist5", "hist10", "hist25", "hist50", "rand25", "rand50"],
    "capacity": ["cap_xs", "cap_d1", "cap_s", "ref", "cap_l"],
    "capacity, 80,000 / 8,000": ["cap_sbig", "E80000", "cap_lbig"],
}
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def competent(own):
    return own["ratio"] <= 0.5 and abs(own["bias"]) <= 0.05


# ------------------------------------------------------------------------------------------------ per-run quantities

class Probes:
    def __init__(self, path):
        pr = [json.loads(l) for l in open(path)]
        self.n = len(pr)
        op = np.array([not p["determined"] for p in pr])
        L = np.array([p["hist_len"] for p in pr])
        ty = np.array([str(p["settle_type"]) for p in pr])
        c1 = [C.classes(2, [(tuple(a), o) for a, o in p["hist"]], tuple(p["query"]))[1] for p in pr]
        byc = defaultdict(list)
        for j in np.where(op)[0]:
            byc[c1[j]].append(j)
        self.retry = np.where(ty == "retry")[0]
        self.M = [i for i in self.retry if byc.get(c1[i])]
        self.T = [np.array(byc[c1[i]]) for i in self.M]
        self.broad = op & (L >= 1)
        self.n_retry, self.n_M = len(self.retry), len(self.M)
        self.twin_sizes = [len(t) for t in self.T]


def run_quantities(z, pb: Probes, clip=False):
    x = z.reshape(-1, 3).astype(np.float64)          # columns: line naming the queried object, the other, neither
    if clip:
        p = np.clip(sig(x), CLIP, 1 - CLIP); x = np.log(p) - np.log1p(-p)
    p = sig(x)
    M = np.array(pb.M)
    tb = np.array([x[t].mean(0) for t in pb.T])       # (|M|, 3) twin mean logits
    tp = np.array([p[t].mean(0) for t in pb.T])
    lN = x[M, 2]
    oA, oO = tb[:, 0] - tb[:, 2], tb[:, 1] - tb[:, 2]
    return {
        "YL": float(np.mean(x[M, 0] - x[M, 1])), "Yp": float(np.mean(p[M, 0] - p[M, 1])),
        "Yp_all": float(np.mean(p[pb.retry, 0] - p[pb.retry, 1])),
        "XL": float(np.mean(tb[:, 0] - tb[:, 1])), "Xp": float(np.mean(tp[:, 0] - tp[:, 1])),
        "XbL": float(np.mean(x[pb.broad, 0] - x[pb.broad, 1])), "Xbp": float(np.mean(p[pb.broad, 0] - p[pb.broad, 1])),
        "R": float(np.mean(tb[:, 2] - lN)),
        "addp": float(np.mean(sig(lN + oA) - sig(lN + oO))),
        "_lN": lN, "_oA": oA, "_oO": oO,
    }


def additive(lvl, oA, oO):
    return float(np.mean(sig(lvl + oA) - sig(lvl + oO)))


# ------------------------------------------------------------------------------------------------ statistics

def ols(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    A = X * w[:, None]
    return np.linalg.lstsq(A.T @ X, A.T @ y, rcond=None)[0]


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return [None, None]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


class Panel:
    """Unit values V[var][cell_index, seed_index] with a mask of units that enter."""

    def __init__(self, cells, U, mask, var):
        self.cells = cells
        self.V = {k: np.array([[U[c][s][k] if (c in U and s in U[c]) else np.nan for s in SEEDS] for c in cells])
                  for k in var}
        self.m = np.array([[bool(mask.get((c, s), False)) for s in SEEDS] for c in cells])
        rng = np.random.default_rng(20261222)
        self.draws = np.vstack([np.arange(len(SEEDS))[None], rng.integers(0, len(SEEDS), (N_BOOT, len(SEEDS)))])

    def weights(self, b):
        return np.bincount(self.draws[b], minlength=len(SEEDS)).astype(float)

    def cell_means(self, k, b, rows=None):
        w = self.weights(b)[None] * self.m
        rows = np.arange(len(self.cells)) if rows is None else rows
        num = np.nansum(np.where(self.m, self.V[k], 0) * w, 1)
        den = w.sum(1)
        out = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        return out[rows]

    def boot(self, fn):
        """fn(b) -> vector; returns point estimate (draw 0, the actual seeds) and per-draw values."""
        vals = np.array([fn(b) for b in range(N_BOOT + 1)], float)
        return vals[0], vals[1:]


def fit_across(P: Panel, y, xs, rows):
    def f(b):
        Y = P.cell_means(y, b, rows); X = np.column_stack([np.ones(len(rows))] + [P.cell_means(k, b, rows) for k in xs])
        ok = np.isfinite(Y) & np.isfinite(X).all(1)
        return ols(X[ok], Y[ok]) if ok.sum() > len(xs) + 1 else np.full(len(xs) + 1, np.nan)
    return P.boot(f)


def fit_within(P: Panel, y, xs, rows, fe=True):
    def f(b):
        w = P.weights(b)[None] * P.m[rows]
        Y = P.V[y][rows]; Xs = [P.V[k][rows] for k in xs]
        if fe:
            def dm(A):
                mu = np.nansum(np.where(w > 0, A, 0) * w, 1) / np.where(w.sum(1) > 0, w.sum(1), 1)
                return A - mu[:, None]
            Y = dm(Y); Xs = [dm(A) for A in Xs]
        sel = w > 0
        X = np.column_stack(([] if fe else [np.ones(sel.sum())]) + [A[sel] for A in Xs])
        return ols(X, Y[sel], w[sel])
    return P.boot(f)


def summarise(est, draws, names):
    return {n: {"est": float(est[i]), "ci": ci(draws[:, i])} for i, n in enumerate(names)}


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-metrics", action="store_true",
                    help="recompute readings and the report from an existing metrics.json (no bootstrap rerun)")
    a = ap.parse_args(argv)
    arc, out = Path(a.archive), Path(a.out)
    if a.from_metrics:
        return finish(json.load(open(out / "metrics.json")), out)
    out.mkdir(parents=True, exist_ok=True)
    pb = Probes(arc / "eval" / "probes.jsonl")
    per = json.load(open(arc / "analysis" / "per_run.json"))
    per = {k.split("|")[0].split("/out/runs/")[1]: v for k, v in per.items()}
    cells = Z.cells()
    names = [c["name"] for c in cells]

    U, Uc, comp, compPR, raw = {}, {}, {}, {}, {}
    worst = 0.0
    for c in cells:
        U[c["name"]], Uc[c["name"]] = {}, {}
        for s in SEEDS:
            q, qc = {}, {}
            for arm in ("P", "PR"):
                rid = Z.run_id(Z.arm_mix(c["mix"], arm), c["n"], c["steps"], c["config"])
                rel = f"{rid}/seed{s}.npz"
                z = np.load(arc / "runs" / rel)["probes"]
                q[arm] = run_quantities(z, pb); qc[arm] = run_quantities(z, pb, clip=True)
                pr = per[rel]
                # loading check: SC's retry contrast (group 3) from per_run.json
                worst = max(worst, abs(pr["contrast"][3] - q[arm]["Yp_all"]))
                if arm == "P":
                    comp[(c["name"], s)] = competent(pr["own"])
                else:
                    compPR[(c["name"], s)] = competent(pr["own"])
            raw[(c["name"], s)] = q
            for src, dst in ((q, U), (qc, Uc)):
                u = {k: src["P"][k] - src["PR"][k] for k in ("YL", "Yp", "Yp_all", "XL", "Xp", "XbL", "Xbp", "addp")}
                u["R"] = src["P"]["R"]; u["R_PR"] = src["PR"]["R"]; u["R_diff"] = src["P"]["R"] - src["PR"]["R"]
                dst[c["name"]][s] = u
    if worst > 1e-6:
        raise SystemExit(f"loading check failed: max difference {worst}")

    var = ("YL", "Yp", "Yp_all", "XL", "Xp", "XbL", "Xbp", "addp", "R", "R_PR", "R_diff")
    nP = {c: sum(comp[(c, s)] for s in SEEDS) for c in names}
    nB = {c: sum(comp[(c, s)] and compPR[(c, s)] for s in SEEDS) for c in names}
    prim_cells = [c for c in names if nP[c] >= MIN_SEEDS]
    both_cells = [c for c in names if nB[c] >= MIN_SEEDS]
    mask_prim = {(c, s): comp[(c, s)] for c in prim_cells for s in SEEDS}
    mask_both = {(c, s): comp[(c, s)] and compPR[(c, s)] for c in both_cells for s in SEEDS}
    failed_units = [(c, s) for c in names for s in SEEDS if not comp[(c, s)]]

    res = {"spec": "notes/research/PB_SC0_posthoc.md section 1", "loading_check_max_diff": worst,
           "probes": {"retry": pb.n_retry, "retry_with_twin": pb.n_M, "twins_median": float(np.median(pb.twin_sizes)),
                      "twins_min": int(min(pb.twin_sizes)), "twins_max": int(max(pb.twin_sizes)),
                      "distinct_twin_probes": int(len(set(np.concatenate(pb.T).tolist())))},
           "sets": {"primary_cells": prim_cells, "both_competent_cells": both_cells,
                    "competent_P_seeds": nP, "competent_both_seeds": nB,
                    "failed_units": len(failed_units)}}

    P = Panel(prim_cells, U, mask_prim, var)
    Pc = Panel(prim_cells, Uc, mask_prim, var)
    PB_ = Panel(both_cells, U, mask_both, var)
    allr = np.arange(len(prim_cells))

    def models(Pn, y, x, rows):
        o = {}
        for lab, xs in (("M1", [x]), ("M2", [x, "R"])):
            nm = ["a"] + xs
            e, d = fit_across(Pn, y, xs, rows); o[f"{lab} across"] = summarise(e, d, nm)
            e, d = fit_within(Pn, y, xs, rows, fe=True); o[f"{lab} within"] = summarise(e, d, xs)
            e, d = fit_within(Pn, y, xs, rows, fe=False); o[f"{lab} pooled"] = summarise(e, d, nm)
        return o

    res["regressions"] = {
        "primary: log-odds, twin open excess": models(P, "YL", "XL", allr),
        "log-odds, broad open excess (lengths 1-5)": models(P, "YL", "XbL", allr),
        "probability, twin open excess": models(P, "Yp", "Xp", allr),
        "log-odds, clipped at 1e-4": models(Pc, "YL", "XL", allr),
        "log-odds, both arms competent": models(PB_, "YL", "XL", np.arange(len(both_cells))),
    }

    # per-cell table (actual seeds) with intervals
    tab = {}
    for c in names:
        inP = c in prim_cells
        Pn = P if inP else Panel([c], U, {(c, s): True for s in SEEDS}, var)   # failed cell: all its units, own table
        r = [Pn.cells.index(c)]
        row = {"set": "primary" if inP else "failed competence", "competent_P": nP[c], "competent_both": nB[c]}
        for k in ("YL", "XL", "Yp", "Xp", "Yp_all", "XbL", "addp", "R", "R_PR"):
            e, d = Pn.boot(lambda b, k=k: Pn.cell_means(k, b, r))
            row[k] = {"est": float(e[0]), "ci": ci(d[:, 0])}
        e, d = Pn.boot(lambda b: Pn.cell_means("YL", b, r) / Pn.cell_means("XL", b, r))
        row["ratio_L"] = {"est": float(e[0]), "ci": ci(d[:, 0])}
        if not inP:
            m1 = res["regressions"]["primary: log-odds, twin open excess"]["M1 across"]
            row["residual_from_primary_M1"] = row["YL"]["est"] - m1["a"]["est"] - m1["XL"]["est"] * row["XL"]["est"]
        tab[c] = row
    res["cells"] = tab
    # failed-competence units inside primary cells
    res["failed_units_in_primary_cells"] = [{"cell": c, "seed": s, **{k: U[c][s][k] for k in ("YL", "XL", "Yp", "R")}}
                                            for (c, s) in failed_units if c in prim_cells]

    # per-family slopes
    fam = {}
    for f, cs in FAMILIES.items():
        rows = np.array([prim_cells.index(c) for c in cs if c in prim_cells])
        if len(rows) < 3:
            fam[f] = {"cells": [prim_cells[i] for i in rows], "note": "fewer than 3 primary cells"}
            continue
        e, d = fit_across(P, "YL", ["XL"], rows)
        ep, dp = fit_across(P, "Yp", ["Xp"], rows)
        fam[f] = {"cells": [prim_cells[i] for i in rows], "slope_L": {"est": float(e[1]), "ci": ci(d[:, 1])},
                  "slope_p": {"est": float(ep[1]), "ci": ci(dp[:, 1])}}
    res["families"] = fam

    # goal-free hold-out
    train = np.array([i for i, c in enumerate(prim_cells) if c not in GOALFREE])
    held = [c for c in GOALFREE if c in prim_cells]
    hold = {}
    for scale, y, x in (("log-odds", "YL", "XL"), ("probability", "Yp", "Xp")):
        for lab, xs in (("M1", [x]), ("M2", [x, "R"])):
            def resid(b, xs=xs, y=y):
                Y = P.cell_means(y, b, train)
                X = np.column_stack([np.ones(len(train))] + [P.cell_means(k, b, train) for k in xs])
                ok = np.isfinite(Y) & np.isfinite(X).all(1)
                beta = ols(X[ok], Y[ok])
                pred = lambda c: beta[0] + sum(beta[j + 1] * P.cell_means(k, b, [prim_cells.index(c)])[0]  # noqa: E731
                                               for j, k in enumerate(xs))
                obs = lambda c: P.cell_means(y, b, [prim_cells.index(c)])[0]  # noqa: E731
                r = [obs(c) - pred(c) for c in held]
                gf = [obs(c) - pred(c) for c in GF_MEAN if c in prim_cells]
                drop_obs = obs("ref") - obs("hist5"); drop_pred = pred("ref") - pred("hist5")
                return r + [np.mean(gf), drop_obs, drop_pred, drop_pred / drop_obs, obs("ref") - pred("ref")] + list(beta)
            e, d = P.boot(resid)
            keys = [f"residual {c}" for c in held] + ["residual, mean of hist and rand cells", "observed drop ref-hist5",
                                                       "predicted drop ref-hist5", "explained share ref-hist5",
                                                       "residual ref"] + ["a"] + xs
            hold[f"{scale} {lab}"] = summarise(e, d, keys)
    res["goal_free_holdout"] = hold

    # additive-carry check: predicted vs observed probability shift per primary cell
    e, d = P.boot(lambda b: np.r_[P.cell_means("Yp", b), P.cell_means("addp", b)])
    nc = len(prim_cells)
    res["additive_check"] = {
        "mae": {"est": float(np.mean(np.abs(e[:nc] - e[nc:]))), "ci": ci(np.mean(np.abs(d[:, :nc] - d[:, nc:]), 1))},
        "slope_observed_on_predicted": None,
    }
    sl = lambda v: ols(np.column_stack([np.ones(nc), v[nc:]]), v[:nc])[1]  # noqa: E731
    res["additive_check"]["slope_observed_on_predicted"] = {"est": float(sl(e)), "ci": ci([sl(v) for v in d])}

    # Shapley split of the predicted (additive) probability drop: twins' line offsets vs retries' own neutral level
    def split(c1, c2):
        seeds = [s for s in SEEDS if comp[(c1, s)] and comp[(c2, s)]]
        def f(b):
            w = np.bincount(P.draws[b], minlength=len(SEEDS)).astype(float)
            acc = np.zeros(4); W = 0.0
            for si, s in enumerate(SEEDS):
                if s not in seeds or w[si] == 0:
                    continue
                v = np.zeros(4)
                for arm, sgn in (("P", 1), ("PR", -1)):
                    A, B = raw[(c1, s)][arm], raw[(c2, s)][arm]
                    f11 = additive(A["_lN"], A["_oA"], A["_oO"]); f22 = additive(B["_lN"], B["_oA"], B["_oO"])
                    f_offB_lvlA = additive(A["_lN"], B["_oA"], B["_oO"]); f_offA_lvlB = additive(B["_lN"], A["_oA"], A["_oO"])
                    off = 0.5 * ((f11 - f_offB_lvlA) + (f_offA_lvlB - f22))
                    lvl = 0.5 * ((f11 - f_offA_lvlB) + (f_offB_lvlA - f22))
                    v += sgn * np.array([f11 - f22, off, lvl, 0.0])
                v[3] = U[c1][s]["Yp"] - U[c2][s]["Yp"]
                acc += w[si] * v; W += w[si]
            return acc / W if W else np.full(4, np.nan)
        e, d = P.boot(f)
        return summarise(e, d, ["predicted drop", "via twins' line offsets", "via retries' neutral level", "observed drop"])
    res["split"] = {f"ref to {c2}": split("ref", c2) for c2 in ("hist5", "rand25", "hist25") if c2 in prim_cells}
    res["split"].update({"N10000 to N320000 (D1, sign reversed: a rise is negative)": split("N10000", "N320000")})

    finish(res, out)


def finish(res, out):
    readings(res)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "report.md").write_text(report(res))
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    files = [out / "metrics.json", out / "report.md", Path(__file__).resolve()]
    (out / "SHA256SUMS").write_text("".join(f"{h(p)}  {p.name}\n" for p in files))
    print(report(res))


# ------------------------------------------------------------------------------------------------ readings and report

def readings(res):
    r = res["regressions"]["primary: log-odds, twin open excess"]
    rd = {}
    for scope in ("across", "within"):
        b = r[f"M1 {scope}"]["XL"]; lo, hi = b["ci"]
        rd[f"tracks ({scope})"] = ("tracks" + (", consistent with ratio 1" if lo <= 1 <= hi else ", ratio 1 excluded")
                                   if lo > 0 else "not shown")
        c = r[f"M2 {scope}"]["R"]; lo, hi = c["ci"]
        rd[f"registration adds ({scope})"] = ("registration adds (below 0)" if hi < 0 else
                                              "above 0" if lo > 0 else "no added contribution detected")
    h = res["goal_free_holdout"]

    def gf(m, key, drop):
        e, (lo, hi) = h[m][key]["est"], h[m][key]["ci"]
        if lo <= 0 <= hi and abs(e) < 0.25 * abs(drop):
            return "explained by the open excess"
        if hi < 0 and abs(e) >= 0.25 * abs(drop):
            return "not explained (falls more than carry-over predicts)"
        return "not determined"
    drop = h["log-odds M1"]["observed drop ref-hist5"]["est"]
    # review finding 1 (2026-12-22): the mean's bound uses the ref-to-mean drop, as section 1.5 says, not ref-to-hist5
    cl = res["cells"]
    drop_mean = cl["ref"]["YL"]["est"] - float(np.mean([cl[c]["YL"]["est"] for c in GF_MEAN if cl[c]["set"] == "primary"]))
    res["observed drop ref to hist/rand mean (log-odds)"] = drop_mean
    for m in ("log-odds M1", "log-odds M2"):
        rd[f"goal-free hist5 ({m})"] = gf(m, "residual hist5", drop)
        rd[f"goal-free hist/rand mean ({m})"] = gf(m, "residual, mean of hist and rand cells", drop_mean)
    m1 = rd["goal-free hist5 (log-odds M1)"]; m2 = rd["goal-free hist5 (log-odds M2)"]
    tr = rd["tracks (across)"].startswith("tracks"); noreg = rd["registration adds (across)"].startswith("no added")
    if tr and noreg and m1.startswith("explained"):
        overall = "carry-over favoured"
    elif m1.startswith("not explained"):
        overall = "separate movement favoured, " + ("by registration" if (m2.startswith("explained") or
                                                                          rd["registration adds (across)"].startswith("registration adds"))
                                                   else "not by the registration measured here")
    else:
        overall = "mixed / not determined"
    rd["overall"] = overall
    res["readings"] = rd


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def fe(d):
    return f"{f3(d['est'])} ({f3(d['ci'][0])} to {f3(d['ci'][1])})"


def report(res):
    L = ["# PB_SC0 automatic report (post hoc; does not change PB_SC's frozen readings)", "",
         f"Written by `scripts/research/PB_SC0_posthoc.py`. Loading check: max |difference| from SC's retry contrast "
         f"{res['loading_check_max_diff']:.2e}. Retries with an open twin: {res['probes']['retry_with_twin']} of "
         f"{res['probes']['retry']} (twins per retry: median {res['probes']['twins_median']:.0f}, "
         f"{res['probes']['twins_min']} to {res['probes']['twins_max']}; {res['probes']['distinct_twin_probes']} distinct open probes).",
         f"Primary cells: {len(res['sets']['primary_cells'])}; both-competent cells: "
         f"{len(res['sets']['both_competent_cells'])}; units with an incompetent P run: {res['sets']['failed_units']}.", "",
         "Y = retry shift, X = open excess (P minus PR), R = P's registration (log-odds). 95% seed-cluster bootstrap.", "",
         "## Readings", ""]
    L += [f"- {k}: **{v}**" for k, v in res["readings"].items()]
    L += ["", "## Regressions", "", "| Variant | Model | Scope | slope on X | coefficient on R |", "|---|---|---|---|---|"]
    for var, o in res["regressions"].items():
        for k, v in o.items():
            mdl, scope = k.split()
            xk = [n for n in v if n not in ("a", "R")][0]
            L.append(f"| {var} | {mdl} | {scope} | {fe(v[xk])} | {fe(v['R']) if 'R' in v else ''} |")
    L += ["", "## Goal-free hold-out (fit on cells without goal-free or random episodes)", "",
          "| Scale, model | quantity | estimate (95%) |", "|---|---|---|"]
    for m, o in res["goal_free_holdout"].items():
        for k, v in o.items():
            L.append(f"| {m} | {k} | {fe(v)} |")
    a = res["additive_check"]
    L += ["", "## Additive-carry check (probability)", "",
          f"Mean absolute error of the additive prediction over primary cells: {fe(a['mae'])}; slope of observed on "
          f"predicted: {fe(a['slope_observed_on_predicted'])}.", "",
          "| Contrast | quantity | estimate (95%) |", "|---|---|---|"]
    for m, o in res["split"].items():
        for k, v in o.items():
            L.append(f"| {m} | {k} | {fe(v)} |")
    L += ["", "## Per-family slopes (cell means, descriptive)", "", "| Family | cells | slope, log-odds | slope, probability |",
          "|---|---|---|---|"]
    for f, v in res["families"].items():
        if "slope_L" in v:
            L.append(f"| {f} | {len(v['cells'])} | {fe(v['slope_L'])} | {fe(v['slope_p'])} |")
        else:
            L.append(f"| {f} | {len(v['cells'])} | {v['note']} | |")
    L += ["", "## Every cell (actual seeds; failed-competence cells use their incompetent units and are not in any fit)", "",
          "| Cell | set | comp. P / both | Y log-odds | X log-odds | Y/X | Y prob | X prob | additive pred. prob | R (P) | R (PR) | R (P) - R (PR) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in res["cells"].items():
        L.append(f"| {c} | {r['set']} | {r['competent_P']} / {r['competent_both']} | {fe(r['YL'])} | {fe(r['XL'])} | "
                 f"{f3(r['ratio_L']['est'])} | {f3(r['Yp']['est'])} | {f3(r['Xp']['est'])} | {f3(r['addp']['est'])} | "
                 f"{f3(r['R']['est'])} | {f3(r['R_PR']['est'])} | {f3(r['R']['est'] - r['R_PR']['est'])} |")
    L += ["", "Failed-competence cells, residual of Y (log-odds) from the primary across-conditions M1 fit (point estimate):"]
    L += [f"- {c}: {f3(r['residual_from_primary_M1'])}" for c, r in res["cells"].items() if "residual_from_primary_M1" in r]
    fu = res["failed_units_in_primary_cells"]
    L += ["", f"Incompetent P units inside primary cells (not in any fit): {len(fu)}."]
    for u in fu:
        L.append(f"- {u['cell']} seed {u['seed']}: Y {f3(u['YL'])}, X {f3(u['XL'])}, Y prob {f3(u['Yp'])}, R {f3(u['R'])}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
