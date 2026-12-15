"""Score the frozen predictions of PB_SC mechanically (design, section 7). CPU.

    python -m wf.research.pb_sc.analysis --out ROOT --tables T.pkl --predictions predictions.json --dest DIR --workers 24

Writes metrics.json, per_run.json, report.md and SHA256SUMS. Every reading is produced here by the design's rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.pb_sc import cells as Z
from wf.research.pb_sc import learners as Q
from wf.research.pb_sc import measure as M
from wf.research.pb_sc import run as R

MODELS = ("A", "B", "C")
BASELINES = ("exact", "shrink", "zero", "carry")
SEEN = ("ref", "N5000", "N80000", "P5", "cap_s")     # conditions W6 ran at LR1: not prospective
MARGIN, ADEQUATE, MIN_COMP, MIN_SEEDS, N_BOOT = 0.05, 0.05, 0.75, 6, 10_000
DIRECTIONS = {"D1 more episodes at 2,000 steps": ("N320000", "N10000"),
              "D2 more steps at 320,000 episodes": ("E320000", "N320000"),
              "D3 larger network": ("cap_l", "ref"),
              "D4 a quarter of goal-free exploration retained": ("hist25", "ref")}
RETRY = 3
CHAINS = {"episodes, 2,000 steps": ["N2500", "N5000", "N10000", "ref", "N40000", "N80000", "N160000", "N320000"],
          "episodes, passes fixed": ["E2500", "E5000", "E10000", "ref", "E40000", "E80000", "E160000", "E320000"],
          "steps, 20,000 episodes": ["T500", "ref", "T8000", "T32000"],
          "steps, 320,000 episodes": ["N320000T500", "N320000", "N320000T8000", "E320000"],
          "privileged share": ["share1", "share2", "share5", "share10", "share25", "share50", "ref"],
          "privileged share, large": ["share1big", "share5big", "share10big", "share25big", "E80000"],
          "goal-free episodes retained": ["ref", "hist5", "hist10", "hist25", "hist50"],
          "random episodes added": ["ref", "rand25", "rand50"],
          "capacity": ["cap_xs", "cap_s", "ref", "cap_l"], "depth at width 128": ["cap_d1", "ref"],
          "capacity, large": ["cap_sbig", "E80000", "cap_lbig"]}

_G: dict = {}


def _init(ev, tables):
    from wf.research.pb_sc import plan as P
    ev = Path(ev)
    tab = Q.Tables(tables)
    _G.update(pb=M.Probes(ev), own=M.Own(ev, tab), it=Q.Items(tab, R.probe_rows(ev)),
              pl=P.Plan(json.load(open(ev / "episodes.json"))))


def level_plan(delta: float) -> dict:
    """The exact interventional predictions with every unsettled goal take raised by delta nats (the average-distortion
    summary put through the planners); exact probabilities clipped to [0.02, 0.98] first, as W8's planted predictor."""
    pl = _G["pl"]

    def up(pi):
        x = M.lgt(np.clip(pi, 0.02, 0.98)) + 1e-3 * pi + np.where((pi > 1e-12) & (pi < 1 - 1e-12), delta, 0.0)
        return M.sig(x)
    return pl.evaluate(up(pl.pi_root), up(pl.pi_child))


def measure_run(job):
    path, mix = job
    z = np.load(path)
    pb, pl, it = _G["pb"], _G["pl"], _G["it"]
    p = M.sig(z["probes"])
    t, e = it.interventional(), it.p("h", mix)
    use = np.repeat(pb.open, 3) & np.tile([True, True, False], pb.n)
    d = (e - t)[use]
    out = {"contrast": pb.contrast(p).tolist(), "means": pb.means(p)[:, :2].tolist(), "nats": pb.nats(p).tolist(),
           "own": _G["own"].score(M.sig(z["events"]), mix),
           "position": float((p - t)[use] @ d / (d @ d)) if (d @ d) > 1e-9 else None,
           "rmse_logged": float(np.sqrt(np.mean((p - e)[use] ** 2))),
           "rmse_interventional": float(np.sqrt(np.mean((p - t)[use] ** 2)))}
    root = M.sig(z["root"]).reshape(-1, 6)
    ch = np.zeros(len(pl.child_rows)); ch[pl.child_idx] = M.sig(z["child"])
    ch = ch.reshape(-1, 12, 4, 6)
    lp = z["info"].astype(np.float64)
    look = np.tile(np.arange(12) < 6, pl.n)
    q = np.zeros((len(lp), 4))
    q[look] = np.exp(lp[look, :4]); q[~look, :2] = np.exp(lp[~look, 4:6])
    q = (q / q.sum(1, keepdims=True)).reshape(-1, 12, 4)
    out["plan"] = pl.evaluate(root, ch, q)
    out["plan_takes"] = pl.evaluate(root, ch)
    if "ck" in z:
        out["ck_contrast"] = [pb.contrast(M.sig(c)).tolist() for c in z["ck"]]
        out["meta"] = {k: v for k, v in json.loads(str(z["meta"])).items() if k != "run"}
        out["ck_val"] = z["ck_val"].tolist()
    return out


# ------------------------------------------------------------------------------------------------ statistics


def ci(x, level=0.95):
    from scipy import stats
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float(x.mean()) if len(x) else None, None, None]
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def reading(x, p_adj=None) -> str:
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < MIN_SEEDS:
        return "not read (too few seeds)"
    p = stats.ttest_1samp(x, 0).pvalue if p_adj is None else p_adj
    lo, hi = ci(x, 0.90)[1:]
    if p <= 0.05 and abs(x.mean()) >= MARGIN:
        return "rises" if x.mean() > 0 else "falls"
    if -MARGIN <= lo and hi <= MARGIN:
        return "no change (inside the margin)"
    return "not determined"


def holm(ps: dict) -> dict:
    out, run = {}, 0.0
    ks = sorted(ps, key=ps.get)
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k])); out[k] = run
    return out


def spearman(a, b):
    from scipy import stats
    return float(stats.spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def loo_linear_mae(x, y) -> float:
    """Leave-one-cell-out error of a straight line from x to y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i
        X = np.c_[np.ones(k.sum()), x[k]]
        b = np.linalg.lstsq(X, y[k], rcond=None)[0]
        err.append(abs(b[0] + b[1] * x[i] - y[i]))
    return float(np.mean(err))


def predicted_contrast(pred, cell, model) -> np.ndarray:
    """Predicted privileged effect: the (named minus other) contrast of the privileged arm minus the replayed arm's."""
    if model == "carry":
        a, b = (np.array(pred["params"]["w6_reference"][k]) for k in ("P", "PR"))
    else:
        a, b = (np.array(pred["cells"][cell]["arms"][k][model]["means"]) for k in ("P", "PR"))
    return (a[:, 0] - a[:, 1]) - (b[:, 0] - b[:, 1])


def analyse(per: dict, pred: dict, seeds) -> dict:
    """per[cell][arm][seed] -> measure_run output."""
    names = [c["name"] for c in Z.cells()]
    out: dict = {"cells": {}}
    eff: dict = {}
    for c in names:
        rec: dict = {}
        ok = [s for s in seeds if all(s in per[c][a] for a in ("P", "PR", "S"))]
        rec["seeds"] = len(ok)
        comp = {a: [M.competent(per[c][a][s]["own"]) for s in ok] for a in ("P", "PR", "S")}
        rec["competent_share"] = {a: float(np.mean(v)) if v else 0.0 for a, v in comp.items()}
        rec["own_ratio"] = {a: ci([per[c][a][s]["own"]["ratio"] for s in ok]) for a in comp}
        rec["own_bias"] = {a: ci([per[c][a][s]["own"]["bias"] for s in ok]) for a in comp}
        rec["interpreted"] = bool(len(ok) >= MIN_SEEDS and rec["competent_share"]["P"] >= MIN_COMP)
        rec["both_competent"] = bool(rec["interpreted"] and rec["competent_share"]["PR"] >= MIN_COMP)
        if len(ok) >= 2:
            g = lambda a, k: np.array([per[c][a][s][k] for s in ok], float)  # noqa: E731
            pe = g("P", "contrast") - g("PR", "contrast")
            eff[c] = dict(zip(ok, pe))
            rec["effect"] = {n: ci(pe[:, i]) for i, n in enumerate(M.GROUPS)}
            rec["effect_signs"] = {n: int((pe[:, i] > 0).sum()) for i, n in enumerate(M.GROUPS)}
            ps = g("P", "contrast") - g("S", "contrast")
            rec["effect_vs_same_information"] = {n: ci(ps[:, i]) for i, n in enumerate(M.GROUPS)}
            nt = g("P", "nats") - g("PR", "nats")
            rec["effect_nats"] = {n: ci(nt[:, i]) for i, n in enumerate(M.GROUPS[:3] + ("all open",))}
            rec["means"] = {a: g(a, "means").mean(0).round(4).tolist() for a in ("P", "PR", "S")}
            rec["position"] = ci([per[c]["P"][s]["position"] for s in ok])
            rec["rmse_logged"] = ci(g("P", "rmse_logged")); rec["rmse_interventional"] = ci(g("P", "rmse_interventional"))
            for pl in ("plan", "plan_takes"):
                rec[pl] = {}
                for w in ("voi", "thr"):
                    for k in ("regret", "premature_L", "regret_L", "regret_T"):
                        v = np.array([[per[c][a][s][pl][w][k] for a in ("P", "PR", "S")] for s in ok])
                        rec[pl][f"{w} {k}"] = {"P": ci(v[:, 0]), "PR": ci(v[:, 1]), "S": ci(v[:, 2]),
                                               "P-PR": ci(v[:, 0] - v[:, 1]), "P-S": ci(v[:, 0] - v[:, 2])}
            if "ck_contrast" in per[c]["P"][ok[0]]:
                ck = g("P", "ck_contrast") - g("PR", "ck_contrast")
                rec["effect_at_checkpoints"] = ck.mean(0).round(4).tolist()
        rec["predicted"] = {m: predicted_contrast(pred, c, m).round(4).tolist() for m in MODELS + BASELINES}
        out["cells"][c] = rec

    # 1. the primary score
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(seeds), (N_BOOT, len(seeds)))
    sets = {"primary: new conditions, competent privileged arm": [c for c in names if c not in SEEN and out["cells"][c]["interpreted"]],
            "all new conditions": [c for c in names if c not in SEEN and out["cells"][c]["seeds"] >= MIN_SEEDS],
            "new conditions, both arms competent": [c for c in names if c not in SEEN and out["cells"][c]["both_competent"]],
            "conditions W6 already had": [c for c in SEEN if out["cells"][c]["interpreted"]]}
    for f in sorted({c["factor"] for c in Z.cells()}):
        sets[f"factor: {f}"] = [c["name"] for c in Z.cells() if c["factor"] == f and out["cells"][c["name"]]["interpreted"]]
    out["scores"] = {}
    for label, cs in sets.items():
        if not cs:
            out["scores"][label] = {"cells": 0}; continue
        E = np.full((len(seeds), len(cs), len(M.GROUPS)), np.nan)
        for j, c in enumerate(cs):
            for s, v in eff[c].items():
                E[list(seeds).index(s), j] = v
        Bm = np.array([np.nanmean(E[b], 0) for b in boot])                     # (boot, cells, groups)
        r = {"cells": len(cs), "mae": {}, "mae_open": {}, "mae_settled": {}}
        bmae = {}
        for m in MODELS + BASELINES:
            q = np.array([predicted_contrast(pred, c, m) for c in cs])
            a = np.abs(np.nanmean(E, 0) - q)
            bmae[m] = np.nanmean(np.abs(Bm - q), (1, 2))
            r["mae"][m] = [float(a.mean()), *np.nanquantile(bmae[m], (0.025, 0.975)).tolist()]
            r["mae_open"][m], r["mae_settled"][m] = float(a[:, :3].mean()), float(a[:, 3:].mean())
        r["difference"] = {f"{m} - {b}": [r["mae"][m][0] - r["mae"][b][0],
                                          *np.nanquantile(bmae[m] - bmae[b], (0.025, 0.975)).tolist()]
                           for m in MODELS for b in MODELS + BASELINES if m != b}
        r["verdict"] = {}
        for m in MODELS:
            beats = all(r["difference"][f"{m} - {b}"][2] < 0 for b in BASELINES)
            ok = r["mae"][m][0] <= ADEQUATE
            r["verdict"][m] = ("supported" if beats and ok else "better than every baseline, not adequate" if beats
                               else "fails")
        r["lowest"] = min(MODELS, key=lambda m: r["mae"][m][0])
        out["scores"][label] = r

    # 2. the four directional tests on the retry effect (Holm)
    from scipy import stats
    raw, vals = {}, {}
    for k, (hi, lo) in DIRECTIONS.items():
        ss = [s for s in seeds if s in eff.get(hi, {}) and s in eff.get(lo, {})]
        v = np.array([eff[hi][s][RETRY] - eff[lo][s][RETRY] for s in ss])
        vals[k] = v
        raw[k] = float(stats.ttest_1samp(v, 0).pvalue) if len(v) >= MIN_SEEDS and v.std() > 0 else 1.0
    adj = holm(raw)
    out["directions"] = {}
    for k, (hi, lo) in DIRECTIONS.items():
        v = vals[k]
        rd = reading(v, adj[k]) if len(v) else "not read (too few seeds)"
        pr = {}
        for m in MODELS + BASELINES:
            d = predicted_contrast(pred, hi, m)[RETRY] - predicted_contrast(pred, lo, m)[RETRY]
            cl = "falls" if d <= -MARGIN else "rises" if d >= MARGIN else "no change (inside the margin)"
            pr[m] = {"predicted": float(d), "class": cl, "confirmed": bool(cl == rd)}
        out["directions"][k] = {"estimate": ci(v), "ci90": ci(v, 0.9)[1:], "p_holm": adj[k], "reading": rd,
                                "signs": [int((v > 0).sum()), int((v < 0).sum())], "models": pr,
                                "cells_competent": [out["cells"][x]["interpreted"] for x in (hi, lo)]}

    # 3. persist, shrink or grow along each resource (exploratory)
    out["chains"] = {}
    for k, cs in CHAINS.items():
        good = [c for c in cs if out["cells"][c]["interpreted"]]
        if len(good) < 2:
            out["chains"][k] = {"cells": good}; continue
        a, b = good[0], good[-1]
        ss = [s for s in seeds if s in eff[a] and s in eff[b]]
        d = np.array([eff[b][s] - eff[a][s] for s in ss])
        out["chains"][k] = {"cells": good, "from": a, "to": b,
                            "change": {n: {"estimate": ci(d[:, i]), "reading": reading(d[:, i])}
                                       for i, n in enumerate(M.GROUPS)},
                            "position": {c: out["cells"][c]["position"] for c in good}}

    # 4. the planner
    cs = [c for c in names if out["cells"][c]["interpreted"]]
    if len(cs) >= 8:
        Y = np.full((len(seeds), len(cs)), np.nan); X = Y.copy(); H = Y.copy(); PM = Y.copy()
        for j, c in enumerate(cs):
            for s in eff[c]:
                i = list(seeds).index(s); a, b = per[c]["P"][s], per[c]["PR"][s]
                Y[i, j] = a["plan"]["voi"]["regret"] - b["plan"]["voi"]["regret"]
                X[i, j] = a["nats"][3] - b["nats"][3]
                H[i, j] = a["plan_takes"]["voi"]["regret"] - b["plan_takes"]["voi"]["regret"]
                PM[i, j] = np.mean(a["contrast"][:3]) - np.mean(b["contrast"][:3])
        th = {m: np.array([pred["cells"][c]["arms"]["P"][m]["plan"]["voi"]["regret"]
                           - pred["cells"][c]["arms"]["PR"][m]["plan"]["voi"]["regret"] for c in cs])
              for m in MODELS + ("exact", "shrink")}
        grid = np.linspace(-3, 8, 221)
        lv = np.array([level_plan(g)["voi"]["regret"] for g in grid])
        chosen = out["scores"]["primary: new conditions, competent privileged arm"].get("lowest", "C")

        def stats_for(y, x, h, pm):
            t = {f"theory {m}": v for m, v in th.items()}
            t["average log-odds distortion"] = x
            t["average log-odds distortion through the planner"] = np.interp(x, grid, lv)
            t["average probability distortion"] = pm
            t["measured takes at the planner's histories, exact looks"] = h
            return {k: {"spearman": spearman(v, y), "loo_linear_mae": loo_linear_mae(v, y),
                        "direct_mae": None if k in ("average log-odds distortion", "average probability distortion")
                        else float(np.mean(np.abs(v - y)))} for k, v in t.items()}
        mean = lambda b: [np.nanmean(q[b], 0) for q in (Y, X, H, PM)]  # noqa: E731
        base = stats_for(*mean(np.arange(len(seeds))))
        bs = [stats_for(*mean(b)) for b in boot[:1000]]
        a, b = f"theory {chosen}", "average log-odds distortion"
        dm = [q[a]["loo_linear_mae"] - q[b]["loo_linear_mae"] for q in bs]
        ds = [q[a]["spearman"] - q[b]["spearman"] for q in bs]
        lo, hi = np.quantile(dm, (0.025, 0.975))
        out["planner"] = {"cells": cs, "predictors": base, "chosen_model": chosen,
                          "observed": dict(zip(cs, np.nanmean(Y, 0).round(4).tolist())),
                          "theory": {m: dict(zip(cs, v.round(4).tolist())) for m, v in th.items()},
                          "loo_mae_difference": [base[a]["loo_linear_mae"] - base[b]["loo_linear_mae"], float(lo), float(hi)],
                          "spearman_difference": [base[a]["spearman"] - base[b]["spearman"],
                                                  *np.quantile(ds, (0.025, 0.975)).tolist()],
                          "reading": "the theory's error profile predicts regret better" if hi < 0 else
                          "the average distortion predicts regret better" if lo > 0 else "not determined"}
    return out


def fmt(x, d=3):
    return "n/a" if x is None or x[0] is None else f"{x[0]:+.{d}f} ({x[1]:+.{d}f} to {x[2]:+.{d}f})" if x[1] is not None else f"{x[0]:+.{d}f}"


def report(m: dict) -> str:
    L = ["# PB_SC automatic report", "", "Written by `wf/research/pb_sc/analysis.py`; not edited. Effects are the privileged "
         "arm minus its replayed control in (probability under the line naming the object minus under the line naming the "
         "other). Intervals are 95% over training seeds unless stated.", "", "## Scores of the frozen predictions", ""]
    for k, r in m["scores"].items():
        if not r["cells"]:
            continue
        L += [f"**{k}** ({r['cells']} cells)", "", "| Model | Mean absolute error (95%) | open | settled | verdict |", "|---|---|---|---|---|"]
        L += [f"| {a} | {v[0]:.4f} ({v[1]:.4f} to {v[2]:.4f}) | {r['mae_open'][a]:.4f} | {r['mae_settled'][a]:.4f} | "
              f"{r['verdict'].get(a, 'baseline')} |" for a, v in r["mae"].items()]
        L += [""]
    L += ["## Directional tests on the retry effect", "", "| Test | Estimate | Holm p | Reading | Predicted A / B / C | Confirmed |", "|---|---|---|---|---|---|"]
    for k, r in m["directions"].items():
        L.append(f"| {k} | {fmt(r['estimate'])} | {r['p_holm']:.2g} | {r['reading']} | " +
                 " / ".join(f"{r['models'][x]['predicted']:+.2f}" for x in MODELS) + " | " +
                 (", ".join(x for x in MODELS if r["models"][x]["confirmed"]) or "none") + " |")
    L += ["", "## Every cell", "", "| Cell | Competent share P / PR / S | " + " | ".join(M.GROUPS) + " | position | regret P-PR |",
          "|---|---|" + "---|" * (len(M.GROUPS) + 2)]
    for c, r in m["cells"].items():
        if "effect" not in r:
            L.append(f"| {c} | no data |" + " |" * (len(M.GROUPS) + 2)); continue
        q = r["competent_share"]
        L.append(f"| {c} | {q['P']:.2f} / {q['PR']:.2f} / {q['S']:.2f} | " + " | ".join(fmt(r["effect"][g], 2) for g in M.GROUPS) +
                 f" | {fmt(r['position'], 2)} | {fmt(r['plan']['voi regret']['P-PR'], 2)} |")
    L += ["", "## Change along each resource (exploratory)", "", "| Resource | From, to (competent ends) | " + " | ".join(M.GROUPS) + " |",
          "|---|---|" + "---|" * len(M.GROUPS)]
    for k, r in m["chains"].items():
        if "change" in r:
            L.append(f"| {k} | {r['from']} to {r['to']} | " + " | ".join(f"{fmt(v['estimate'], 2)}: {v['reading']}" for v in r["change"].values()) + " |")
    if "planner" in m:
        p = m["planner"]
        L += ["", "## Planner regret across cells (value-of-information planner, privileged minus replayed)", "",
              f"Reading: **{p['reading']}** (model {p['chosen_model']}; leave-one-cell-out error difference "
              f"{fmt(p['loo_mae_difference'])}; rank-correlation difference {fmt(p['spearman_difference'])}).", "",
              "| Predictor | Rank correlation | Leave-one-out linear error, points | Direct error, points |", "|---|---|---|---|"]
        L += [f"| {k} | {v['spearman']:+.2f} | {v['loo_linear_mae']:.3f} | {'n/a' if v['direct_mae'] is None else format(v['direct_mae'], '.3f')} |"
              for k, v in p["predictors"].items()]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("out", "tables", "predictions", "dest"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    a = ap.parse_args(argv)
    root, pred = Path(a.out), json.load(open(a.predictions))
    jobs = {}
    for c in Z.cells():
        for arm in ("P", "PR", "S"):
            mix = Z.arm_mix(c["mix"], arm)
            rid = Z.run_id(mix, c["n"], c["steps"], c["config"])
            for s in Z.SEEDS:
                p = root / "runs" / rid / f"seed{s}.npz"
                if p.exists():
                    jobs.setdefault((str(p), json.dumps(mix)), []).append((c["name"], arm, s))
    st = {(c, s): root / "stage1" / c / f"seed{s}.npz" for c in R.CONFIGS for s in Z.SEEDS}
    st = {k: p for k, p in st.items() if p.exists()}
    per = {c["name"]: {x: {} for x in ("P", "PR", "S")} for c in Z.cells()}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(root / "eval"), a.tables)) as ex:
        res = list(ex.map(measure_run, [(p, json.loads(m)) for p, m in jobs]))
        r1 = list(ex.map(measure_run, [(str(p), {"hist": 1.0}) for p in st.values()]))
    for (k, places), r in zip(jobs.items(), res):
        for c, arm, s in places:
            per[c][arm][s] = r
    _init(root / "eval", a.tables)
    m = analyse(per, pred, Z.SEEDS)
    m["n_run_files"] = len(jobs); m["n_expected"] = len(Z.runs()) * len(Z.SEEDS)
    m["stage1"] = {c: {"competent": int(sum(M.competent(r["own"]) for (x, _), r in zip(st, r1) if x == c)),
                       "n": sum(x == c for x, _ in st),
                       "contrast": np.mean([r["contrast"] for (x, _), r in zip(st, r1) if x == c], 0).round(4).tolist()}
                   for c in R.CONFIGS if any(x == c for x, _ in st)}
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(dest / "metrics.json", "w"), indent=1)
    json.dump({p + "|" + mx: r for ((p, mx), r) in zip(jobs, res)}, open(dest / "per_run.json", "w"))
    (dest / "report.md").write_text(report(m))
    (dest / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((dest / f).read_bytes()).hexdigest()}  {f}\n"
                                             for f in ("metrics.json", "per_run.json", "report.md")))


if __name__ == "__main__":
    main()
