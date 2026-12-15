"""PB-STQ: competence gate and main analysis of the pretrained version (PB_STQ_design.md, sections 5 and 6). NumPy only.

    python scripts/research/PBSTQ_analysis.py gate ROOT N ITEMS OUT.json        (calibration runs: neutral line only)
    python scripts/research/PBSTQ_analysis.py main ROOT ITEMS OUTDIR
"""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, laws as LW                                            # noqa: E402

CAL_CELLS, CALIB_SEEDS = ("cal-natural", "cal-placebo"), (9801, 9802)
CELL_RHO = {"coupled-none": 1, "coupled-full": 1, "uncoupled-full": 0, "legit-full": 1, "placebo-none": 1, "placebo-full": 1}
#          legit-full is stored under key 1 ("the arm with the association"); its player is uncoupled


def competence(L, I) -> dict:
    """Neutral-line competence of one run: registration by kind, and calibration on every open take."""
    reg = {k: float((L[I.t] - L[I.s])[I.kind == k].mean()) for k in AN.KINDS}
    ix = np.concatenate([I.t, I.open]); q = I.ref["0"][ix, 2]; p = np.clip(LW.expit(L[ix]), 1e-6, 1 - 1e-6)
    kl = lambda a: float(np.mean(q * np.log(q / a) + (1 - q) * np.log((1 - q) / (1 - a))))            # noqa: E731
    return {**reg, "kl": kl(p), "kl_constant": kl(np.full_like(q, q.mean()))}


def gate(root, n, items_file, out):
    """Pass if at least 3 of the 4 calibration runs lower failed retries and carried takes by 2 nats or more and fit the open
    takes with at most half the divergence of the best constant. Locks are judged separately ("locks": at least 2 nats in at
    least 3 of 4): they decide only whether the locked-box reading is made."""
    I = AN.Items(json.load(open(items_file))); rows = {}
    for c in CAL_CELLS:
        for s in CALIB_SEEDS:
            d = Path(root) / f"stq/calib/n{n}/{c}/seed{s}"
            if (d / "DONE").exists():
                rows[f"{c}/{s}"] = competence(np.load(d / "scores.npz")["L"][-1, :, 0].astype(float), I)
    ok = [r["retry"] >= 2 and r["carried"] >= 2 and r["kl"] <= .5 * r["kl_constant"] for r in rows.values()]
    res = {"n": int(n), "runs": rows, "pass": len(rows) == 4 and sum(ok) >= 3,
           "locks": len(rows) == 4 and sum(r["locked"] >= 2 for r in rows.values()) >= 3}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
    return res


def load(root):
    sc = {}
    for c, r in CELL_RHO.items():
        for d in sorted((Path(root) / "stq/main" / c).glob("seed*")):
            if (d / "DONE").exists():
                sc.setdefault((c, r), {})[int(d.name[4:])] = np.load(d / "scores.npz")["L"].astype(float)
    return sc


def value(sc, cell, I, key, mask=None, at=-1):
    return {s: float(np.mean(AN.run_stats(a, I, mask)[key][at])) for s, a in sc.get((cell, CELL_RHO[cell]), {}).items()}


def analyse(sc, I, locks: bool = True) -> dict:
    lock = I.mask(kind=["locked"])
    reg = AN.registered(sc, "coupled-full", I, rcell="uncoupled-full")
    ns = len(value(sc, "coupled-full", I, "dp_set"))
    tests = {
        # Q1 support: the settled shift without taught settled cases, minus with them (coupled player, natural words)
        "Q1": AN.stat(AN.minus(value(sc, "coupled-none", I, "dp_set"), value(sc, "coupled-full", I, "dp_set"))),
        # Q2 carry-over on registered items: coupled minus exposure-matched uncoupled, nats
        "Q2": AN.stat(AN.col(reg, "G_set")) if len(reg) >= max(3, .75 * ns) else None,
        # Q3 meaning: locked boxes never taught, placebo words minus natural words
        "Q3": AN.stat(AN.minus(value(sc, "placebo-none", I, "dp_set", lock), value(sc, "coupled-none", I, "dp_set", lock)))}
    ph = LW.holm({k: v["p"] if v else 1.0 for k, v in tests.items()})
    for k, m in (("Q1", AN.MARGIN_P), ("Q2", AN.MARGIN_NAT), ("Q3", AN.MARGIN_P)):
        if tests[k]:
            tests[k].update(p_holm=ph[k], margin=m); tests[k]["reading"] = AN.reading(tests[k], m)
        else:
            tests[k] = {"reading": "not read: too few registered items", "n": len(reg)}
    out = {"tests": tests, "seeds": ns, "locks_gate": locks,
           "registered": {"coupled": AN.registered_summary(sc, "coupled-full", I, rcell="uncoupled-full"),
                          "legitimate": AN.registered_summary(sc, "legit-full", I, rcell="uncoupled-full")}, "cells": {}}
    for c in CELL_RHO:
        if (c, CELL_RHO[c]) not in sc:
            continue
        out["cells"][c] = {}
        for kn, m in (("all", None),) + tuple((k, I.mask(kind=[k])) for k in AN.KINDS):
            out["cells"][c][kn] = {q: AN.stat(value(sc, c, I, q, m)) for q in
                                   ("dp_set", "dp_twin", "G_set", "G_twin", "r_ne", "r_al", "r_ot", "flip", "reg_share")}
            nck = next(iter(sc[(c, CELL_RHO[c])].values())).shape[0]
            out["cells"][c][kn]["curve"] = {q: [AN.stat(value(sc, c, I, q, m, at=t))["mean"] for t in range(nck)]
                                            for q in ("dp_set", "dp_twin", "G_set", "G_twin", "r_ne")}
    return out


def main(root, items_file, outdir):
    I = AN.Items(json.load(open(items_file))); sc = load(root)
    g = Path(root) / "stq/gate.json"
    res = analyse(sc, I, json.load(open(g))["locks"] if g.exists() else False)
    o = Path(outdir); o.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(o / "PB_STQ_metrics.json", "w"), indent=0)
    L = ["# PB-STQ automatic report", "", f"Seeds: {res['seeds']}.", "", "| Test | Estimate | 95% interval | Holm p | Seeds positive | Reading |", "|---|---|---|---|---|---|"]
    for k, t in res["tests"].items():
        L.append(f"| {k} | {t['mean']:+.3f} | {t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f} | {t['p_holm']:.2g} | {t['n_pos']} of {t['n']} | {t['reading']} |"
                 if "ci95" in t else f"| {k} | | | | | {t['reading']} |")
    for nm, r in res["registered"].items():
        if r:
            L += ["", f"Registered items, {nm} association minus uncoupled: settled goal effect {r['G_set']['mean']:+.2f} nats "
                  f"({r['G_set']['ci95'][0]:+.2f} to {r['G_set']['ci95'][1]:+.2f}), probability {r['dp_set']['mean']:+.4f} "
                  f"({r['dp_set']['ci95'][0]:+.4f} to {r['dp_set']['ci95'][1]:+.4f}); on their open twins {r['G_twin']['mean']:+.2f} nats, "
                  f"{r['dp_twin']['mean']:+.3f}; carry-over ratio {r['kappa']['mean']:.2f} ({r['kappa']['class']}); items per seed {r['n']['mean']:.0f}."]
    L += ["", "| Cell | Kind | Settled shift, probability | Twin shift | Settled, nats | Twin, nats | Registration, neutral line |", "|---|---|---|---|---|---|---|"]
    for c, ks in res["cells"].items():
        for kn, v in ks.items():
            L.append(f"| {c} | {kn} | " + " | ".join(f"{v[q]['mean']:+.3f} ({v[q]['ci95'][0]:+.3f} to {v[q]['ci95'][1]:+.3f})" if v[q]['ci95'][0] is not None else f"{v[q]['mean']:+.3f}"
                                                        for q in ("dp_set", "dp_twin", "G_set", "G_twin", "r_ne")) + " |")
    (o / "PB_STQ_report.md").write_text("\n".join(L) + "\n")
    with open(o / "SHA256SUMS", "w") as f:
        for n in ("PB_STQ_metrics.json", "PB_STQ_report.md"):
            f.write(f"{hashlib.sha256((o / n).read_bytes()).hexdigest()}  {n}\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"gate": gate, "main": main}[sys.argv[1]](*sys.argv[2:])
