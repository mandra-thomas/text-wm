"""C5 (exploratory, post hoc; review fixes 2026-12-09): a cue-only baseline for the twin-versus-failure comparisons of X1
and X2. Twins and failures differ in history length and in how recently the goal object was mentioned; this asks how
much those cues alone separate twins from failures, and whether they account for the within-pair margin changes and the
C2 direction.

Per item, from its history text (the task line excluded):
  n_steps            actions in the history
  since_mention      actions since the last step whose text names the goal object (n_steps + 1 if never named)
  mention_count      times the goal object is named
  never_mentioned    1 if never named
(a) cue-only AUC: out-of-fold AUC of a logistic regression of twin (1) against failure (0) on the four cues, 5 folds
    grouped by game (fold = game index mod 5 over sorted game ids), features standardized within the training folds.
(b) per model and readout: the within-pair margin change m = (aligned - swapped)_twin - (aligned - swapped)_failure, in
    nats, regressed on d_since = since_mention(twin) - since_mention(failure) and d_len = n_steps(twin) - n_steps(failure)
    with an intercept; game-clustered sandwich standard errors (CR1), t intervals with games - 1 df.
(c) per model and readout: the AUC change (aligned minus swapped AUC of twins against failures) within strata of d_since
    (<= 0, 1, >= 2), with a 2,000-draw game bootstrap (seed 20261209).
Nothing here is pre-specified; no label is assigned.

    python scripts/research/c5_cue_baseline.py --archive RESEARCH_2026_12_DIR --out notes/research/c5_cue_baseline.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261209
B = 2000
ONE_OBJECT = ("pick", "clean", "heat", "cool")


def cues(t: dict) -> dict:
    """Cues from the history text, the task line excluded; a step is the initial observation (0) or an action and its
    observation."""
    goal = t["goal_object"]
    pat = re.compile(rf"\b{re.escape(goal)}\b")
    steps, cur = [], []
    for line in t["history_text"].split("\n"):
        if line.startswith("Your task is to:"):
            continue
        if line.startswith("> "):
            steps.append("\n".join(cur)); cur = [line]
        else:
            cur.append(line)
    steps.append("\n".join(cur))
    n = len(steps) - 1  # actions
    named = [i for i, s in enumerate(steps) if pat.search(s)]
    return {"n_steps": n, "since_mention": (n - named[-1]) if named else n + 1,
            "mention_count": sum(len(pat.findall(s)) for s in steps), "never_mentioned": int(not named)}


def load_scores(d: Path) -> dict:
    out = {}
    for line in open(d / "scores.jsonl"):
        r = json.loads(line)
        out[(r["transition_id"], r["condition"])] = float(r["L"])
    return out


def auc(pos, neg, wp=None, wn=None) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    wp = np.ones(len(pos)) if wp is None else wp
    wn = np.ones(len(neg)) if wn is None else wn
    order = np.argsort(neg, kind="stable")
    sneg, cw = neg[order], np.concatenate([[0.0], np.cumsum(wn[order])])
    lo, hi = np.searchsorted(sneg, pos, "left"), np.searchsorted(sneg, pos, "right")
    den = wp.sum() * wn.sum()
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / den) if den > 0 else float("nan")


def logistic_fit(X, y, ridge=1e-3, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def cue_auc(pairs: list, feats: dict) -> dict:
    """Out-of-fold AUC of twin (1) vs failure (0) from the cues; folds by game."""
    keys = ("n_steps", "since_mention", "mention_count", "never_mentioned")
    rows = [(f["game_id"], 0, [feats[f["id"]][k] for k in keys]) for f, _ in pairs] + \
           [(t["game_id"], 1, [feats[t["id"]][k] for k in keys]) for _, t in pairs]
    games = sorted({g for g, _, _ in rows})
    fold = {g: i % 5 for i, g in enumerate(games)}
    X = np.array([r[2] for r in rows], float); y = np.array([r[1] for r in rows], float)
    fo = np.array([fold[r[0]] for r in rows])
    score = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
        score[te] = Xte @ logistic_fit(Xtr, y[tr])
    single = {k: auc(X[y == 1, i], X[y == 0, i]) for i, k in enumerate(keys)}
    return {"n_pairs": len(pairs), "cue_only_auc_out_of_fold": auc(score[y == 1], score[y == 0]),
            "single_cue_auc_in_sample (twin > failure)": single,
            "mean_cues": {"twin": {k: float(X[y == 1, i].mean()) for i, k in enumerate(keys)},
                          "failure": {k: float(X[y == 0, i].mean()) for i, k in enumerate(keys)}}}


def clustered_ols(y, X, g) -> dict:
    """OLS with CR1 game-clustered standard errors and t(G-1) intervals."""
    from scipy.stats import t as tdist

    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    groups = sorted(set(g))
    G = len(groups)
    meat = np.zeros((k, k))
    for grp in groups:
        idx = [i for i, x in enumerate(g) if x == grp]
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    c = G / (G - 1) * (n - 1) / (n - k)
    V = c * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    q = tdist.ppf(0.975, G - 1)
    return {"coef": beta.tolist(), "se": se.tolist(), "ci95": [[b - q * s, b + q * s] for b, s in zip(beta, se)],
            "n_pairs": n, "n_games": G}


def per_model(pairs, feats, L, arms, rng_seed) -> dict:
    a, s = arms
    ok = [(f, t) for f, t in pairs if all((x["id"], y) in L for x in (f, t) for y in (a, s))]
    if len(ok) < 10:
        return {"n_pairs": len(ok)}
    m = np.array([(L[(t["id"], a)] - L[(t["id"], s)]) - (L[(f["id"], a)] - L[(f["id"], s)]) for f, t in ok])
    d_since = np.array([feats[t["id"]]["since_mention"] - feats[f["id"]]["since_mention"] for f, t in ok], float)
    d_len = np.array([feats[t["id"]]["n_steps"] - feats[f["id"]]["n_steps"] for f, t in ok], float)
    g = [f["game_id"] for f, _ in ok]
    # a term with no variance is collinear with the intercept (in the mention-matched comparison every failure is one
    # step longer than its twin); it is dropped and recorded
    cols, terms, dropped = [np.ones(len(m))], ["intercept"], []
    for name, v in (("d_since_mention", d_since), ("d_n_steps", d_len)):
        if v.std() > 0:
            cols.append(v); terms.append(name)
        else:
            dropped.append(f"{name} (constant at {v[0]:g})")
    reg = clustered_ols(m, np.column_stack(cols), g)
    reg["terms"], reg["dropped_constant_terms"] = terms, dropped
    reg["mean_margin_change_nats"] = float(m.mean())
    # (c) AUC change within strata of d_since
    games = sorted(set(g)); gi = np.array([games.index(x) for x in g])
    strata = {"d_since <= 0": d_since <= 0, "d_since = 1": d_since == 1, "d_since >= 2": d_since >= 2}
    rng = np.random.default_rng(rng_seed)
    W = np.stack([np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)) for _ in range(B)])[:, gi]
    fa = np.array([L[(f["id"], a)] for f, _ in ok]); fs = np.array([L[(f["id"], s)] for f, _ in ok])
    ta = np.array([L[(t["id"], a)] for _, t in ok]); ts = np.array([L[(t["id"], s)] for _, t in ok])
    out_strata = {}
    for name, mask in strata.items():
        if mask.sum() < 10:
            out_strata[name] = {"n_pairs": int(mask.sum())}
            continue
        d = auc(ta[mask], fa[mask]) - auc(ts[mask], fs[mask])
        draws = []
        for w in W:
            ww = w[mask].astype(float)
            if ww.sum() > 0:
                draws.append(auc(ta[mask], fa[mask], ww, ww) - auc(ts[mask], fs[mask], ww, ww))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        out_strata[name] = {"n_pairs": int(mask.sum()), "dAUC": d, "ci95": [float(lo), float(hi)]}
    return {"regression": reg, "dAUC_by_d_since": out_strata}


def build_pairs(items: list, kind: str) -> list:
    by = {t["id"]: t for t in items}
    if kind == "vs_failure":
        return [(by[t["pair_id"]], t) for t in items if t["item_set"] == "twin" and t["pair_id"] in by]
    mf = {t["pair_id"]: t for t in items if t["item_set"] == "mfail"}
    return [(mf[t["pair_id"]], t) for t in items if t["item_set"] == "twin" and t["pair_id"] in mf]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = Path(a.archive)
    load = lambda p: [json.loads(l) for l in open(p)]
    studies = {
        "X1": (load(A / "X/x1/items/items_x1_v2.jsonl"), A / "X/x1/runs/chat",
               {"R1 full": ("aligned", "swapped"), "R2 yes/no": ("yn_aligned", "yn_swapped")}),
        "X2 TextWorld": ([t for t in load(A / "X2/items/items_x2_textworld.jsonl") if t.get("role", "intermediate") == "intermediate"],
                         A / "X2/textworld/runs/chat", {"R2 yes/no": ("yn_aligned", "yn_swapped")}),
        "X2 ALFWorld one-object stratum": ([t for t in load(A / "X2/items/items_x2_alfworld.jsonl")
                                            if t.get("put_form") and t.get("task_kind") in ONE_OBJECT],
                                           A / "X2/alfworld/runs/chat", {"R2 yes/no": ("yn_aligned", "yn_swapped")}),
    }
    res = {"check": "C5 cue-only baseline", "status": "exploratory, post hoc (not pre-specified; no label)",
           "seed": SEED, "bootstrap": B, "studies": {}}
    for name, (items, runs, readouts) in studies.items():
        feats = {t["id"]: cues(t) for t in items}
        node = {}
        for kind in ("vs_failure", "vs_mention_matched_failure"):
            pairs = build_pairs(items, kind)
            entry = {"cue_only": cue_auc(pairs, feats), "models": {}}
            for d in sorted(runs.glob("*")):
                L = load_scores(d)
                for rd, arms in readouts.items():
                    entry["models"].setdefault(d.name, {})[rd] = per_model(pairs, feats, L, arms, SEED)
            node[kind] = entry
        res["studies"][name] = node
        print(name, {k: round(v["cue_only"]["cue_only_auc_out_of_fold"], 3) for k, v in node.items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
