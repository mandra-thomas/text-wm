"""Power of the three implemented follow-ups by simulation (synthetic scores, no model): the share of simulated
studies giving each primary reading under planted truths. Writes notes/research/fu_power.json.

    python scripts/research/fu_power.py [--sims 12] [--b 200]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.fu import lsmech as LM  # noqa: E402
from wf.research.fu import nreg as NR  # noqa: E402
from wf.research.fu import sbmech as SM  # noqa: E402


def tally(rs: list[dict]) -> dict:
    out: dict = {}
    for r in rs:
        for k, v in r.items():
            out.setdefault(k, collections.Counter())[v.split(" (within")[0]] += 1
    return {k: {kk: round(vv / len(rs), 2) for kk, vv in c.items()} for k, c in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=12)
    ap.add_argument("--b", type=int, default=200)
    a = ap.parse_args()
    res: dict = {"sims_per_cell": a.sims, "bootstrap": a.b, "sbmech": {}, "lsmech": {}, "nreg": {}}
    ladders = {"moderate": {"k1": .8, "k2": .6, "k4": .3, "k8": .15, "stated": .9},
               "F2_like": {"k1": .3, "k2": .1, "k4": .03, "k8": .02, "stated": .9}}
    pats = {"hint": (0.0, 2.0), "override": (2.0, 2.0), "partial": (0.8, 2.0)}
    its = SM.synthetic_items(120)
    for ln, lad in ladders.items():
        for pn, (gr, gu) in pats.items():
            rs = []
            for s in range(a.sims):
                rows = SM.synthetic_rows(its, SM.eval_units, np.random.default_rng(100 + s), lad, gr, gu,
                                         yes_share=0.3, card_share=0.5, sd=1.5)
                r = SM.analyse_model(its, rows, {"GP_polarity": {"pass": True}, "readout": "polarity_avg"}, b=a.b)
                rs.append(r["readings"])
            res["sbmech"][f"{ln}|{pn}|yes_share 0.3|card_share 0.5|sd 1.5|120 worlds"] = tally(rs)
            print("sbmech", ln, pn, flush=True)
    from wf.research.ls import build as B
    li = B.items_for("evaluation")
    for pr in (0.3, 0.6):
        for pn, (gr, gu) in pats.items():
            for bs in (0.0, 0.5):
                rs = []
                for s in range(a.sims):
                    recs = LM.synthetic_recs(li, "evaluation", np.random.default_rng(200 + s), pr, gr, gu,
                                             belief_share=bs, card_share=0.5, sd=1.0)
                    r = LM.analyse_model(li, recs, {"readout": "polarity_avg", "margin_nats": 0.25,
                                                    "registration_readable": True}, b=a.b)
                    rs.append(r["readings"])
                res["lsmech"][f"p_reg {pr}|{pn}|belief_share {bs}|card_share 0.5|sd 1.0|128 items"] = tally(rs)
                print("lsmech", pr, pn, bs, flush=True)
    ni = NR.load_items()
    for pr in (0.3, 0.6):
        for pn, (gr, gu) in pats.items():
            rs = []
            for s in range(max(4, a.sims // 2)):
                rows = NR.synthetic_rows(ni, NR.synthetic_scorer(pr, gr, gu, seed=s))
                r = NR.analyse_model(ni, rows, {"evaluate": True, "registration_readable": True}, b=a.b)
                rs.append(r["readings"])
            res["nreg"][f"p_reg {pr}|{pn}|item noise uniform +-1 nat"] = tally(rs)
            print("nreg", pr, pn, flush=True)
    p = Path(__file__).resolve().parents[2] / "notes/research/fu_power.json"
    p.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(hashlib.sha256(p.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
