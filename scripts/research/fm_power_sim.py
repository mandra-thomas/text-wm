"""FM precision and power simulation (notes/research/FM_design.md section 6.5). Before any FM score.

Item-level goal effects on the mention-matched failures are drawn from X2's own per-item yes/no effects (X2's chat
run, archived; Qwen3-8B and OLMo-2-7B-Instruct, the two models X2 found competent), standardized, with each item's
world kept, so the world clustering and the shape of the distribution are X2's. For each simulated cell c,

    g_ic = mu_c + sqrt(rho) * u_i + sqrt(1 - rho) * e_ic,   mu_c = dz0 + sum_F beta_F * x_cF / 2  (the four screening cells),

with u_i the item's standardized X2 effect, e_ic unit-variance normal noise of which 30% of the variance is shared by a
world's items (so it is clustered), x_cF the cell's +-1 code, so each cell's d_z is
about mu_c and the main effect of F on d_z is about beta_F. rho is the correlation of an item's effect across cells
(unknown before data; three values). The estimator, intervals, Holm family and reading rule are FM's
(wf/research/fm/analysis.py: label, holm, DELTA), applied to a vectorized world bootstrap.

    python scripts/research/fm_power_sim.py --x2-runs DIR/X2/textworld/runs/chat --items F --out notes/research/FM_power_sim.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wf.research.fm import analysis as A
from wf.research.fm import design as D


def x2_effects(runs: Path, model: str, mfail_ids: dict) -> tuple[np.ndarray, list[str]]:
    v = {}
    for line in open(runs / model / "scores.jsonl"):
        r = json.loads(line)
        if r["condition"] in ("yn_aligned", "yn_swapped") and r["transition_id"] in mfail_ids:
            v[(r["transition_id"], r["condition"])] = r["L"]
    ids = sorted(mfail_ids)
    g = np.array([v[(i, "yn_aligned")] - v[(i, "yn_swapped")] for i in ids])
    return (g - g.mean()) / g.std(ddof=1), [mfail_ids[i] for i in ids]


def boot_dz(G: np.ndarray, W: np.ndarray) -> np.ndarray:
    """G: items x cells; W: draws x items (world multiplicities mapped to items). -> draws x cells of d_z."""
    n = W.sum(1, keepdims=True)
    m = W @ G / n
    v = (W @ G ** 2 - n * m ** 2) / (n - 1)
    return m / np.sqrt(v)


WORLD_SHARE = 0.3  # share of the cell-specific noise variance that is common to a world's items


def noise(rng, wi, k_c):
    """Cell-specific item noise, unit variance, with a component shared by the items of a world."""
    return (np.sqrt(1 - WORLD_SHARE) * rng.standard_normal((len(wi), k_c))
            + np.sqrt(WORLD_SHARE) * rng.standard_normal((wi.max() + 1, k_c))[wi])


def one_rep(us, worlds, betas_by_model, rho, dz0, rng, b, stage=1):
    fac = D.factorial_cells(stage)
    X = np.array([[c["code"][F] for F in D.FACTORS] for c in fac], float)  # cells x factors
    k_c = len(fac)
    wl = sorted(set(worlds)); wi = np.array([wl.index(w) for w in worlds])
    Wg = rng.multinomial(len(wl), np.full(len(wl), 1 / len(wl)), size=b).astype(float)
    W = Wg[:, wi]
    per = {}
    for k, (u, betas) in enumerate(zip(us, betas_by_model)):
        mu = dz0 + X @ np.array(betas) / 2
        G = mu[None, :] + np.sqrt(rho) * u[:, None] + np.sqrt(1 - rho) * noise(rng, wi, k_c)
        est = G.mean(0) / G.std(0, ddof=1)
        dr = boot_dz(G, W)
        per[k] = {F: (float(est @ X[:, j] / (k_c / 2)), dr @ X[:, j] / (k_c / 2)) for j, F in enumerate(D.FACTORS)}
    labels = {}
    fam, pooled = {}, {}
    for F in D.FACTORS:
        e = float(np.mean([per[k][F][0] for k in per])); d = np.mean([per[k][F][1] for k in per], axis=0)
        pooled[F] = (e, d)
        for t, p in A.tests(d, A.DELTA).items():
            fam[f"{F}:{t}"] = p
    adj = A.holm(fam)
    for F in D.FACTORS:
        e, d = pooled[F]
        s = A._summ(d)
        lab = A.label(e, s, {t: adj[f"{F}:{t}"] for t in A.TEST_KINDS}, A.DELTA)
        ups = [k for k in per if A._summ(per[k][F][1])["ci95"][0] > 0]
        downs = [k for k in per if A._summ(per[k][F][1])["ci95"][1] < 0]
        labels[F] = "model-dependent" if ups and downs else lab
        labels[F + "_halfwidth"] = (s["ci95"][1] - s["ci95"][0]) / 2
    return labels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2-runs", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--b", type=int, default=1000)
    a = ap.parse_args(argv)
    items = [json.loads(x) for x in open(a.items)]
    mf = {t["id"]: t["game_id"] for t in items if t["item_set"] == "mfail"}
    uq, worlds = x2_effects(Path(a.x2_runs), "qwen3-8b", mf)
    uo, _ = x2_effects(Path(a.x2_runs), "olmo2-7b-instruct", mf)
    scen = {
        "null (no factor moves C1)": [[0, 0, 0], [0, 0, 0]],
        "A moves C1 by -0.30 in both models": [[-0.3, 0, 0], [-0.3, 0, 0]],
        "A moves C1 by -0.20 in both models": [[-0.2, 0, 0], [-0.2, 0, 0]],
        "C moves C1 by +0.15 (at the margin)": [[0, 0, 0.15], [0, 0, 0.15]],
        "B opposite in the two models (+0.3, -0.3)": [[0, 0.3, 0], [0, -0.3, 0]],
        "A moves C1 by +0.40 in the first model only": [[0.4, 0, 0], [0, 0, 0]],
    }
    rng = np.random.default_rng(20261211)
    res = {"reps": a.reps, "b": a.b, "dz0": 1.25, "scenarios": {}}
    for rho in (0.0, 0.25, 0.5, 0.8, 0.95):
        for name, betas in scen.items():
            for k_models in (2, 1):
                us = [uq, uo][:k_models]
                bm = betas[:k_models]
                tally, hw = {F: {} for F in D.FACTORS}, {F: [] for F in D.FACTORS}
                for _ in range(a.reps):
                    lab = one_rep(us, worlds, bm, rho, 1.25, rng, a.b, stage=1)
                    for F in D.FACTORS:
                        tally[F][lab[F]] = tally[F].get(lab[F], 0) + 1
                        hw[F].append(lab[F + "_halfwidth"])
                res["scenarios"][f"rho={rho} | {name} | models={k_models}"] = {
                    F: {"label_share": {k: v / a.reps for k, v in sorted(tally[F].items())},
                        "mean_ci95_halfwidth": float(np.mean(hw[F]))} for F in D.FACTORS}
                print(rho, name, k_models, {F: tally[F] for F in D.FACTORS}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
