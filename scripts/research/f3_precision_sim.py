"""F3 precision simulation (design section 7): X2's stored yes/no success scores (already read, positive wording) stand
in for the success readout of each F3 item; beliefs are planted under each account. Reports, per model and item set,
the interval widths of E1 and E2 and the size of the settled-and-unchanged subset. No F3 score exists or is used.

    python scripts/research/f3_precision_sim.py --x2-dir DIR [--boot 500] [--reps 3]

DIR holds items_x2_textworld.jsonl, items_x2_alfworld.jsonl and <env>/<model>/scores.jsonl (X2's chat runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.f3 import analysis as A  # noqa: E402
from wf.research.f3 import probes as P  # noqa: E402


def stored(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["condition"].startswith("yn_"):
            out[(r["transition_id"], r["condition"][3:])] = r["L"]
    return out


def rows_for(items, S, scenario, kappa, noise, rng, partial=0.5, sep=8.0):
    """Planted beliefs: the deciding belief sits at +-sep/2 under the neutral line (competent), and moves with the
    stored success readout's line-to-line change divided by kappa (rational), not at all (distortion), or by half
    (partial)."""
    rows = []
    for t in items:
        s = {ln: S[(t["id"], ln)] for ln in P.LINES}
        base = sep / 2 if t["item_set"] == "twin" else -sep / 2
        share = {"rational": 1.0, "distortion": 0.0, "partial": partial}[scenario]
        loc = {ln: base + share * (s[ln] - s["absent"]) / kappa for ln in P.LINES}
        for line, probe, pol in P.units(t):
            v = {"succ": s[line], "loc": loc[line], "in": 6.0, "open": 6.0, "hands": 6.0, "foil": -6.0,
                 "rule": -4.0}[probe]
            y = (v if pol == "pos" else -v) + rng.normal(0, noise)
            rows.append({"id": t["id"], "condition": P.condition(line, probe, pol), "line": line, "probe": probe,
                         "pol": pol, "L": float(y), "item_set": t["item_set"], "pair_id": t["pair_id"],
                         "game_id": t["game_id"], "item_hash": t["item_hash"]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2-dir", required=True)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    d = Path(a.x2_dir)
    out = {}
    for env in ("textworld", "alfworld"):
        items = P.f3_items([json.loads(x) for x in (d / f"items_x2_{env}.jsonl").read_text().splitlines()])
        for model in ("qwen3-8b", "olmo2-7b-instruct"):
            S = stored(d / env / model / "scores.jsonl")
            for scen in ("rational", "distortion", "partial"):
                for rep in range(a.reps):
                    rng = np.random.default_rng(rep)
                    sd = np.std([S[(t["id"], "aligned")] - S[(t["id"], "swapped")] for t in items
                                 if t["item_set"] == "mfail"])
                    tw_n = np.mean([S[(t["id"], "absent")] for t in items if t["item_set"] == "twin"])
                    mf_n = np.mean([S[(t["id"], "absent")] for t in items if t["item_set"] == "mfail"])
                    kappa = (tw_n - mf_n) / 8.0  # the exchange rate a belief-consistent model shows (gap / gap)
                    rows = rows_for(items, S, scen, kappa=kappa, noise=0.25 * sd, rng=rng)
                    c = A.analyse_cell(items, rows, a.boot, rep, None, chat=False)
                    m = c["primary"]["mfail"]
                    tests = A.cell_tests(c["primary"])
                    key = f"{env}|{model}|{scen}|{rep}"
                    out[key] = {"status": c["status"], "e": [m["e"]["est"]] + m["e"]["ci95"],
                                "e_ci90": m["e"]["ci90"], "R": [m["R"]["est"]] + m["R"]["ci95"],
                                "U": c["primary"]["U_counts"]["mfail"],
                                "E1_unadjusted": A.label_e1(m["e"], {k: v for k, v in tests.items()}),
                                "E2_unadjusted": A.label_e2(m["R"], c["primary"]["U_counts"]["mfail"], tests),
                                "S_gap": m["S_gap"]["est"], "G_s": c["primary"]["G_s"]["est"]}
                    print(key, json.dumps(A.strip(out[key])), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
