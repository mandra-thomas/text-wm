"""Independent recompute of the NGC4666 primary estimates (design EXP2, section 11 "Recompute").

Reads only the per-item file written by `python -m wf.research.ngc.analysis` (one JSON row per model, failure item,
condition and readout: model, id, game_id, cond, readout, L, control) and recomputes, in plain Python without the
analysis package, for every model and readout that has scores:
  - the reference effect G = mean over items of L(real) - L(swapped);
  - every primary share of the model (section 5): mean numerator / mean (real - swapped) on the same items
    (role: real+both minus swapped+both, all items; assertion and listed-word shares: the assertion (or word) about X
    minus the same sentence about the control object, items with a control object), with its item count, numerator
    in nats and G on the same items.
It then compares each with the metrics file (tolerance 1e-9 relative). With --with-ci it also recomputes the
game-clustered percentile intervals from the documented draw convention (numpy default_rng(seed).integers(0, K,
(B, K)) over games sorted by name; ratio recomputed in every resample; numpy's default quantile), which needs numpy.

  python scripts/ngc_recompute.py --per-item per_item.jsonl --metrics metrics.json [--with-ci]
Exit 0 if every value agrees, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict

PRIMARIES = {"qwen3.5-9b": ("role", "assert_share", "word_share"), "qwen3-8b": ("role",),
             "llama3.1-8b": ("role",), "ministral3-8b-it": ("role", "assert_share", "word_share")}
NUMERATOR = {"role": ("real_both", "swapped_both", False), "assert_share": ("swapped_assert_x", "swapped_assert_c", True),
             "word_share": ("swapped_word_x", "swapped_word_c", True)}
REL_TOL = 1e-9


def load(path: str) -> dict:
    """{(model, readout): {id: {"game": g, "control": bool, "L": {cond: L}}}}"""
    out: dict = defaultdict(dict)
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            d = out[(r["model"], r["readout"])].setdefault(r["id"], {"game": r["game_id"], "control": r["control"],
                                                                      "L": {}})
            if r["cond"] in d["L"]:
                raise SystemExit(f"duplicate row {r['model']} {r['readout']} {r['id']} {r['cond']}")
            d["L"][r["cond"]] = float(r["L"])
    return out


def mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def recompute(items: dict, model: str) -> dict:
    ids = sorted(items)
    G = [items[i]["L"]["real"] - items[i]["L"]["swapped"] for i in ids
         if "real" in items[i]["L"] and "swapped" in items[i]["L"]]
    out = {"G": {"estimate": mean(G), "n": len(G)}}
    for e in PRIMARIES[model]:
        a, b, ctrl = NUMERATOR[e]
        use = [i for i in ids if all(c in items[i]["L"] for c in (a, b, "real", "swapped"))
               and (items[i]["control"] or not ctrl)]
        num = [items[i]["L"][a] - items[i]["L"][b] for i in use]
        g = [items[i]["L"]["real"] - items[i]["L"]["swapped"] for i in use]
        out[e] = {"estimate": math.fsum(num) / math.fsum(g), "n": len(use), "numerator_nats": mean(num),
                  "G_same_items": mean(g), "ids": use}
    return out


def ci(items: dict, use: list[str], a: str, b: str, level: float, B: int, seed: int) -> list[float]:
    import numpy as np

    games = sorted({items[i]["game"] for i in items})
    gi = {g: k for k, g in enumerate(games)}
    K = len(games)
    num, den = np.zeros(K), np.zeros(K)
    for i in use:
        k = gi[items[i]["game"]]
        num[k] += items[i]["L"][a] - items[i]["L"][b]
        den[k] += items[i]["L"]["real"] - items[i]["L"]["swapped"]
    draws = np.random.default_rng(seed).integers(0, K, (B, K))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num[draws].sum(1) / den[draws].sum(1)
    r = r[np.isfinite(r)]
    al = (1 - level) / 2
    return [float(np.quantile(r, al)), float(np.quantile(r, 1 - al))]


def close(x: float, y: float) -> bool:
    return abs(x - y) <= REL_TOL * max(1.0, abs(x), abs(y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-item", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--with-ci", action="store_true")
    a = ap.parse_args(argv)
    data = load(a.per_item)
    metrics = json.load(open(a.metrics))
    boot = metrics.get("bootstrap", {})
    bad, n_checked = [], 0
    for (model, readout), items in sorted(data.items()):
        mr = metrics["models"][model]["readouts"][readout]
        if "G" not in mr:
            continue  # this readout is not assessable: no estimate to reproduce
        rc = recompute(items, model)
        checks = [("G", rc["G"]["estimate"], mr["G"]["estimate"]), ("G n", rc["G"]["n"], mr["G"]["n"])]
        for e in PRIMARIES[model]:
            m = mr["primaries"][e]
            checks += [(f"{e} estimate", rc[e]["estimate"], m["estimate"]), (f"{e} n", rc[e]["n"], m["n"]),
                       (f"{e} numerator nats", rc[e]["numerator_nats"], m["numerator_nats"]),
                       (f"{e} G same items", rc[e]["G_same_items"], m["G_same_items"])]
            if a.with_ci:
                x, y, _ = NUMERATOR[e]
                c = ci(items, rc[e]["ids"], x, y, m["level"], boot["B"], boot["seed"])
                checks += [(f"{e} ci lo", c[0], m["ci"][0]), (f"{e} ci hi", c[1], m["ci"][1])]
        for name, x, y in checks:
            n_checked += 1
            if not close(x, y):
                bad.append(f"{model} {readout} {name}: recomputed {x!r}, metrics {y!r}")
    print(json.dumps({"checked": n_checked, "disagree": len(bad), "first": bad[:10]}, indent=1))
    return 0 if not bad and n_checked else 1


if __name__ == "__main__":
    sys.exit(main())
