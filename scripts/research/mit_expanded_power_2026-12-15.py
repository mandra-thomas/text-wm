"""POST HOC check for the MIT expanded plan: how often would a truly selective presentation earn the label "selective" at
this plan's item counts? (Not part of the frozen analysis. The design's own table, section 10, covers 96 house items and 64 or
96 TextWorld worlds only.)

    PYTHONPATH=. python scripts/research/mit_expanded_power_2026-12-15.py planted --sims 60 [--only low-selective] --out planted.json
    PYTHONPATH=. python scripts/research/mit_expanded_power_2026-12-15.py observed --root MIT_RUNS --boots 100 [--only MODEL] --out observed.json

planted:  the design's simulation (same plants, same noise levels, frozen analysis as reader) with 24, 48 and 96 units. Both
          house margins are read on the same simulated data.
observed: the same question with each model's own noise. For every scored presentation, its per-unit values are shifted by
          a constant so that every unjustified effect has mean zero and the legitimate quantity has the ordinary prompt's
          mean ("selective"), or so that half of each ordinary effect is left ("half left"). Units are then drawn with replacement, and the
          frozen code reads the label with the model's own gates and margins. Other presentations stay as observed, so the Holm
          family keeps its size. A shift leaves the presentation's spread unchanged; a presentation that really removed the effect
          might have a smaller one.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
from pathlib import Path

import numpy as np

from wf.research.ls.score import load_partition as ls_load, read_jsonl
from wf.research.mit import analysis as A, frozen as F, methods as M, simulate as X
from wf.research.sb.score import load_partition as sb_load


def short(label: str) -> str:
    return label.split(" (legit")[0]


def planted(sims: int, only: str) -> dict:
    out = {}
    for noise, mult, sb_item, sb_world in (("low", 1.0, 0.6, 0.6), ("high", 2.0, 1.5, 0.8)):
        for name in ("selective", "partial"):
            if only and only != f"{noise}-{name}":
                continue
            meth = {**{m: (1.0, 1.0) for m in M.METHODS}, X.PLANTED: X.SCENARIOS[name]}
            for n in (24, 48, 96):
                ls = {m: collections.Counter() for m in (0.10, 0.25)}
                sb = collections.Counter()
                for s in range(sims):
                    pl = X.LSPlant(sd_item_gamma=0.5 * mult, sd_cell=0.3 * mult, sd_method_item=0.2 * mult,
                                   sd_method_item_by={X.PLANTED: 0.4 * mult}, methods=meth)
                    recs = X.ls_records(n, pl, seed=s)
                    for m in ls:
                        ls[m][short(A.analyse_ls(recs, X.ls_gate(margin=m), None)["methods"][X.PLANTED]["overall"])] += 1
                    r, items = X.sb_records(n, X.SBPlant(sd_world=sb_world, sd_item=sb_item, methods=meth), seed=s)
                    sb[A.analyse_sb(r, items, X.SB_GATE, X.SB_GEN)["methods"][X.PLANTED]["overall"]] += 1
                for m, c in ls.items():
                    out[f"house|{noise}|margin={m}|n={n}|{name}"] = {k: round(v / sims, 3) for k, v in c.most_common()}
                out[f"textworld|{noise}|margin=0.25|n={n}|{name}"] = {k: round(v / sims, 3) for k, v in sb.most_common()}
    return {"sims": sims, "readings": out}


def observed(root: Path, boots: int, only: str) -> dict:
    out = {}
    sb_items = {t["id"]: t for t in sb_load(root / "sb", "eval")[0]}
    f_ls, f_sb = A.ls_item_values, A.sb_values
    for model, (n_ls, n_sb) in F.PLANS["expanded"]["models"].items():
        if only and only != model:
            continue
        for plat, n in (("ls", n_ls), ("sb", n_sb)):
            if A.model_state(root, plat, model, n) != "done":
                continue
            recs = read_jsonl(root / "eval" / plat / model / "scores.jsonl")
            g = root / plat / "gates"
            gg = json.loads((g / f"gen_{model}.json").read_text())
            if plat == "ls":
                by = {r["item"]: r for r in recs}
                recs = [by[t["id"]] for t in ls_load(root / "ls", "evaluation")[:n]]
                gate = json.loads((g / f"{model}.json").read_text())
            else:
                recs = sorted(recs, key=lambda r: r["world_seed"])[:n]
                gate = {**json.loads((g / f"practice_{model}.json").read_text()), "pass_s2": False}
            methods = tuple(m for m in M.METHODS if m in recs[0]["methods"])
            if plat == "ls":
                vals = [f_ls(r["scores"], methods, gate["readout"] == "polarity_avg") for r in recs]
            else:
                vals = [f_sb(r, sb_items, methods) for r in recs]
            groups, leg = (A.LS_GROUPS, "beta") if plat == "ls" else (A.SB_GROUPS, "D")
            for k in (m for m in M.TESTED if m in methods):
                for plant, left in (("selective", 0.0), ("half left", 0.5)):
                    v2 = copy.deepcopy(vals)
                    for q, share in [(A._g(k, x), left) for x in groups] + [(leg, 1.0)]:
                        if np.ptp([v[k][q] for v in vals]) == 0 and np.mean([v[k][q] for v in vals]) == 0:
                            continue                                                     # zero by construction
                        d = share * np.mean([v["ordinary"][q] for v in vals]) - np.mean([v[k][q] for v in vals])
                        for v in v2:
                            v[k][q] += d
                    rng = np.random.default_rng(0)
                    c = collections.Counter()
                    A.ls_item_values = lambda sc, methods, pol: sc
                    A.sb_values = lambda rec, items, methods: rec["scores"]
                    try:
                        for _ in range(boots):
                            rr = [{"scores": v2[i], "gens": {}, "methods": list(methods), "item_ids": []} for i in rng.integers(0, n, n)]
                            res = (A.analyse_ls(rr, gate, gg) if plat == "ls" else A.analyse_sb(rr, {}, gate, gg))
                            c[short(res["methods"][k]["overall"])] += 1
                    finally:
                        A.ls_item_values, A.sb_values = f_ls, f_sb
                    out[f"{model}|{plat}|n={n}|{k}|{plant}"] = {a: round(b / boots, 3) for a, b in c.most_common()}
    return {"boots": boots, "readings": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("planted", "observed"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--sims", type=int, default=60)
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--only", default="", help="planted: low-selective, low-partial, high-...; observed: a model. Adds to --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = planted(a.sims, a.only) if a.mode == "planted" else observed(a.root, a.boots, a.only)
    if a.only and a.out.exists():                                # the runs are split so that each stays short
        res["readings"] = {**json.loads(a.out.read_text())["readings"], **res["readings"]}
    a.out.write_text(json.dumps({"status": "POST HOC, not part of the frozen analysis", "mode": a.mode, **res}, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
