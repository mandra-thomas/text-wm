"""Fit the learner models' single numbers on W6's existing scores, and write the frozen predictions for every new cell
(PB_SC design, sections 3 to 5). CPU, minutes. Needs no model of this study.

    python -m wf.research.pb_sc.predict fit  --tables T.pkl --w6 ARCHIVE/W6/out/runs --w6-probes ARCHIVE/B/probes/probes.jsonl --out params.json
    python -m wf.research.pb_sc.predict run  --tables T.pkl --eval EVAL_DIR --params params.json --out predictions.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from wf.research.pb_sc import cells as Z
from wf.research.pb_sc import learners as Q
from wf.research.pb_sc import measure as M
from wf.research.w6 import data as D

MODELS = ("A", "B", "C", "exact", "shrink")


def f_hat(model: str, it, tab, mix, n, steps, cfg, par, done=None) -> np.ndarray:
    """Predicted success probability. `done`: steps taken, for a checkpoint inside a run of `steps`."""
    if model == "A":
        return Q.model_a(it, mix, n, par["kappa"])
    if model == "B":
        return Q.model_b(it, mix, Q.CAP_STATE[cfg])
    if model == "C":
        return Q.model_c(it, tab, mix, Q.lr_time(steps if done is None else done, steps), par["tau"])
    if model == "exact":
        return it.p("h", mix)
    if model == "shrink":
        t = it.interventional()
        return t + par["fraction"] * (it.p("h", mix) - t)
    if model == "zero":
        return it.interventional()
    raise ValueError(model)


# ------------------------------------------------------------------------------------------------ fit on W6

W6_CELLS = [(a, n, 2000, None) for a, n in (("P", 20000), ("PR", 20000), ("S", 20000), ("rand", 20000), ("P5", 20000),
                                            ("P", 5000), ("P", 80000), ("PR", 5000), ("PR", 80000))] + \
           [(a, 20000, 2000, k) for k in (125, 250, 500, 1000) for a in ("P", "PR")]


def fit(a) -> dict:
    tab = Q.Tables(a.tables)
    pr = [json.loads(l) for l in open(a.w6_probes)]
    pr = [p for p in pr if p["gen"] == "LR1" and p["set"] == "int"]
    ix = {(p["probe_id"], r): (i, j) for i, p in enumerate(pr) for j, r in enumerate(("aligned", "other", "neutral"))}
    L = np.array([p["hist_len"] for p in pr]); op = ~np.array([p["determined"] for p in pr])
    ty = np.array([str(p["settle_type"]) for p in pr])
    ms = [op & (L == 0), op & (L >= 1) & (L <= 2), op & (L >= 3), ty == "retry", ty == "locked", ty == "carried"]
    g = lambda f: np.array([[f.reshape(-1, 3)[m, j].mean() for j in (0, 1)] for m in ms])  # noqa: E731
    it = Q.Items(tab, [(p["cues"][r]["task"], D.probe_hist(p), tuple(p["query"])) for p in pr
                       for r in ("aligned", "other", "neutral")])
    obs = []
    for arm, n, _, k in W6_CELLS:
        tot = np.zeros((len(pr), 3)); m = 0
        fn = "scores_final.jsonl.gz" if k is None else f"scores_step{k}.jsonl.gz"
        for s in range(60):
            p = Path(a.w6) / f"ft/sym/ref/n{n}/LR1/{arm}/seed{s}/{fn}"
            if not p.exists():
                continue
            for l in gzip.open(p, "rt"):
                r = json.loads(l)
                if (r["probe_id"], r["role"]) in ix:
                    tot[ix[(r["probe_id"], r["role"])]] += M.sig(r["L_full"])
            m += 1
        obs.append(g(tot / m))
    par, out = {"kappa": 1.0, "tau": 1.0, "fraction": 1.0}, {}
    for model, name, grid in (("A", "kappa", np.geomspace(1e-3, 1e4, 141)), ("C", "tau", np.geomspace(1e-2, 1e3, 201)),
                              ("shrink", "fraction", np.linspace(0, 1.5, 151)), ("B", None, [0]), ("exact", None, [0]),
                              ("zero", None, [0])):
        err = []
        for x in grid:
            q = dict(par, **({name: float(x)} if name else {}))
            err.append(np.mean([np.abs(g(f_hat(model, it, tab, {arm: 1.0}, n, st, "ref", q, k)) - o).mean()
                                for (arm, n, st, k), o in zip(W6_CELLS, obs)]))
        i = int(np.argmin(err))
        if name:
            par[name] = float(grid[i])
        out[model] = {"mae_role_means": float(err[i])}
    ref = {arm: o.tolist() for (arm, n, _, k), o in zip(W6_CELLS, obs) if n == 20000 and k is None}
    return {**par, "fit_error": out, "w6_reference": ref, "criterion": "mean absolute error of the mean success probability under the naming "
            "and the other line, six history groups, seventeen W6 LR1 cells, equal weights"}


# ------------------------------------------------------------------------------------------------ predictions


def plan_items(pl, tab):
    """Items for the planner's takes: roots, then the children whose history can really occur."""
    rows = [(g, h, a) for g, h, a in pl.root_rows]
    reach = np.repeat(pl.reach.reshape(-1), 6)
    ci = [i for i in pl.child_idx if reach[i]]
    rows += [pl.child_rows[i] for i in ci]
    return Q.Items(tab, rows), len(pl.root_rows), np.array(ci)


def plan_arrays(f, n_root, ci, pl):
    ch = np.zeros(len(pl.child_rows)); ch[ci] = f[n_root:]
    return f[:n_root].reshape(-1, 6), ch.reshape(-1, 12, 4, 6)


def run(a) -> dict:
    from wf.research.pb_sc import plan as P
    ev = Path(a.eval)
    tab, par = Q.Tables(a.tables), json.load(open(a.params))
    pb = M.Probes(ev)
    from wf.research.pb_sc import run as R
    it = Q.Items(tab, R.probe_rows(ev))
    own = M.Own(ev, tab)
    pl = P.Plan(json.load(open(ev / "episodes.json")))
    pit, nr, ci = plan_items(pl, tab)
    out = {"params": par, "groups": M.GROUPS, "natural_share_T": pl.share_T, "cells": {}}
    memo: dict = {}
    for c in Z.cells():
        rec = {k: c[k] for k in ("mix", "n", "steps", "config", "factor")}
        rec["arms"] = {}
        for arm in ("P", "PR", "S"):
            mix = Z.arm_mix(c["mix"], arm)
            rec["arms"][arm] = {}
            for m in MODELS + ("zero",):
                key = (json.dumps(mix, sort_keys=True), m, c["n"] if m == "A" else 0, c["steps"] if m == "C" else 0,
                       Q.CAP_STATE[c["config"]] if m == "B" else 0)
                if key not in memo:
                    fa = (tab, mix, c["n"], c["steps"], c["config"], par)
                    f = f_hat(m, it, *fa)
                    root, child = plan_arrays(f_hat(m, pit, *fa), nr, ci, pl)
                    memo[key] = {"means": pb.means(f)[:, :2].tolist(), "nats": pb.nats(f).tolist(),
                                 "own": own.score(f_hat(m, own.it, *fa), mix), "plan": pl.evaluate(root, child)}
                rec["arms"][arm][m] = memo[key]
            rec["arms"][arm]["gains"] = tab.gains(mix)
        out["cells"][c["name"]] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "run"])
    for x in ("tables", "w6", "w6-probes", "eval", "params", "out"):
        ap.add_argument("--" + x)
    a = ap.parse_args(argv)
    r = fit(a) if a.mode == "fit" else run(a)
    json.dump(r, open(a.out, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
