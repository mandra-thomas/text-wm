"""Planted check of PB_SC's scoring (design, section 8): make each learner model, and the exact learner, the truth in
every cell (its predicted values plus seed noise of the size W6 had), run the frozen analysis, and report what it reads.

    python scripts/research/PB_SC_planted.py --predictions predictions.json --eval EVAL --tables T.pkl --out planted.json
"""
import argparse
import json

import numpy as np

from wf.research.pb_sc import analysis as A
from wf.research.pb_sc import cells as Z

SD = 0.03          # seed-to-seed sd of a contrast, about W6's largest


def planted(pred, truth, rng):
    per = {}
    for c in Z.cells():
        per[c["name"]] = {}
        for arm in ("P", "PR", "S"):
            t = pred["cells"][c["name"]]["arms"][arm][truth]
            m = np.array(t["means"])
            per[c["name"]][arm] = {}
            for s in Z.SEEDS:
                con = m[:, 0] - m[:, 1] + rng.normal(0, SD, 6)
                pl = {w: {k: v + rng.normal(0, 0.2) for k, v in t["plan"][w].items()} for w in ("voi", "thr")}
                per[c["name"]][arm][s] = {
                    "contrast": con.tolist(), "means": m.tolist(), "nats": (np.array(t["nats"]) + rng.normal(0, .1, 4)).tolist(),
                    "own": t["own"], "position": 1.0, "rmse_logged": 0.0, "rmse_interventional": 0.1, "plan": pl, "plan_takes": pl}
    return per


def main():
    ap = argparse.ArgumentParser()
    for x in ("predictions", "eval", "tables", "out"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    pred = json.load(open(a.predictions))
    A._init(a.eval, a.tables)
    out = {}
    for truth in ("A", "B", "C", "exact", "zero"):
        m = A.analyse(planted(pred, truth, np.random.default_rng(1)), pred, Z.SEEDS)
        r = m["scores"]["all new conditions"]; p = m["scores"]["primary: new conditions, competent privileged arm"]
        out[truth] = {"primary_cells": p["cells"], "primary_verdict": p.get("verdict"), "all_cells": r["cells"],
                      "mae": {k: round(v[0], 4) for k, v in r["mae"].items()}, "verdict": r["verdict"], "lowest": r["lowest"],
                      "directions": {k: [round(v["estimate"][0], 3), v["reading"], [x for x in "ABC" if v["models"][x]["confirmed"]]]
                                     for k, v in m["directions"].items()},
                      "planner": {k: m.get("planner", {}).get(k) for k in ("reading", "chosen_model", "loo_mae_difference")},
                      "competent_P": {c: v["competent_share"]["P"] for c, v in m["cells"].items() if v["competent_share"]["P"] < 1},
                      "competent_PR_fails": sum(v["competent_share"]["PR"] < 1 for v in m["cells"].values())}
        print(truth, json.dumps(out[truth]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
