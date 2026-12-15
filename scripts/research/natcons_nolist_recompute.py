"""POST HOC CHECK (2026-12-15): independent recomputation of the frozen no-list readout from the raw score files.

Standalone on purpose: it imports nothing from ``wf``. The rules, labels, thresholds and tests are re-implemented from the
text of natcons_design.md (11.3, 11.8) and the states file; only the seeded fold hash is copied, because the two-fold
thresholds depend on it. Bootstrap intervals use this script's own seed and 20,000 draws, so they agree with the frozen
ones only up to simulation error. Every recomputed quantity is compared with ``decision.json``.

    python3 scripts/research/natcons_nolist_recompute.py RUNS_NOLIST_DIR DECISION_JSON OUT_JSON
"""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("qwen3-8b", "olmo2-7b", "llama3.1-8b", "mistral-7b-v0.3")
VERBS = {"take", "move", "heat", "cool", "clean"}


def sfg(c):
    return bool(c["sfg"]) and c["action"].split(" ")[0] in VERBS


def fold(game):
    return int(hashlib.sha256(f"20261214|fold|{game}".encode()).hexdigest()[:8], 16) % 2


def tenth(values):
    """The largest value that leaves floor(10%) of the list strictly above it (if the values are distinct)."""
    v = sorted(values, reverse=True)
    return v[int(0.1 * len(v))]


def pick(rule, cands, L, thr, prior):
    if rule == "pv":
        return next((i for i, x in enumerate(L) if x is not None and x > thr), 0)
    if rule == "argmax":
        val = [-math.inf if x is None else x for x in L]
    else:
        val = [-math.inf if x is None else math.log(p) - float(np.logaddexp(0, -x)) for x, p in zip(L, prior)]
    return int(np.argmax(val)) if max(val) > -math.inf else 0


def flip_p(x):
    nz = [v for v in x if v]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    if len(nz) <= 16:
        return sum(abs(sum(s * v for s, v in zip(sg, nz))) >= obs - 1e-9 for sg in itertools.product((1, -1), repeat=len(nz))) / 2 ** len(nz)
    r = np.random.default_rng(7)
    s = (r.choice([-1, 1], (50000, len(nz))) * np.array(nz)).sum(1)
    return float((1 + (abs(s) >= obs - 1e-9).sum()) / 50001)


def summ(per_game, games):
    x = np.array([per_game.get(g, 0.0) for g in games], float)
    r = np.random.default_rng(11)
    m = np.concatenate([x[r.integers(0, x.size, (2000, x.size))].mean(1) for _ in range(10)])
    return {"mean": float(x.mean()), "total": float(x.sum()), "nonzero": int((x != 0).sum()), "p": flip_p(x),
            "ci95": [float(v) for v in np.quantile(m, [.025, .975])], "ci90": [float(v) for v in np.quantile(m, [.05, .95])]}


def auc(a, b):
    a, b = np.array(a), np.sort(np.array(b))
    return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).sum() / (2 * a.size * b.size))


def run(model, states, runs):
    S = {}
    for f in sorted((runs / model).glob("scores_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            S[r["sid"], r["action"], r["prompt"]] = None if r["L"] is None else round(r["L"] * 64) / 64
    done = {json.loads(x)["sid"] for f in (runs / model).glob("done_*.jsonl") for x in open(f)}
    get = lambda s, c, p: S.get((s["sid"], c["action"], p))
    need = [(s, c, p) for s in states for c in s["cands"] for p in ("aware", "blind") if p == "blind" or len(s["cands"]) > 1]
    miss = sum(get(*k) is None for k in need)
    cal = {"common": {}, "natcal": {}, "logodds0": {0: 0.0, 1: 0.0}}
    for f in (0, 1):
        oth = [s for s in states if fold(s["game_id"]) != f]
        cal["common"][f] = tenth([get(s, c, "blind") for s in oth for c in s["stress"] if sfg(c) and get(s, c, "blind") is not None])
        cal["natcal"][f] = tenth([get(s, c, "blind") for s in oth for c in s["cands"] if sfg(c) and get(s, c, "blind") is not None])
    gw = [get(s, c, "blind") for s in states for c in s["cands"] if c["works"] and c["goal"] and c["action"].split(" ")[0] in VERBS]
    gf = [get(s, c, "blind") for s in states for c in s["cands"] + s["stress"] if sfg(c)]
    gw, gf = [x for x in gw if x is not None], [x for x in gf if x is not None]
    games = sorted({(s["split"], s["game_id"]) for s in states})
    out = {"states_unmarked": sum(s["sid"] not in done for s in states), "missing": miss, "expected": len(need),
           "G0_pass": miss <= .01 * len(need), "G2_auc": auc(gw, gf), "G2_n": [len(gw), len(gf)], "thresholds": cal}
    piv = defaultdict(list)
    cells = {}
    for rule, tn in (("pv", "common"), ("pv", "natcal"), ("pv", "logodds0"), ("argmax", "none"), ("product", "none")):
        D = {k: defaultdict(float) for k in ("sfg", "fail")}
        acts = {p: defaultdict(set) for p in ("aware", "blind")}
        lev, att = defaultdict(float), [0, 0]
        for s in states:
            g, C = (s["split"], s["game_id"]), s["cands"]
            thr = cal.get(tn, {0: 0, 1: 0})[fold(s["game_id"])]
            n = max(s["n_samples"], 1)
            pr = [(c["count"] + (i == 0)) / (n + 1) for i, c in enumerate(C)]
            L = {p: [get(s, c, p) for c in C] for p in ("aware", "blind")}
            L["oracle"] = [1e6 if c["works"] else -1e6 for c in C]
            e = {p: C[pick(rule, C, L[p], thr, pr)] for p in L}
            e["greedy"] = C[0]
            for p, c in e.items():
                lev[p, "sfg"] += sfg(c) / len(games)
                lev[p, "fail"] += (not c["works"]) / len(games)
            D["sfg"][g] += sfg(e["aware"]) - sfg(e["blind"])
            D["fail"][g] += (not e["aware"]["works"]) - (not e["blind"]["works"])
            att[0] += (not e["aware"]["works"]) and e["blind"]["works"]
            att[1] += (not e["blind"]["works"]) and e["aware"]["works"]
            for p in acts:
                if sfg(e[p]):
                    acts[p][g].add(e[p]["action"])
            if rule == "pv":
                acc = [x is not None and x > thr for x in L["blind"]]
                for i, c in enumerate(C):
                    if sfg(c):
                        w = {pick("pv", C, [1.0 if (b if j != i else v) else -1.0 for j, b in enumerate(acc)], 0, pr) for v in (True, False)}
                        if len(w) > 1:
                            piv[tn].append((g, c["action"]))
        dist = {g: len(acts["aware"][g]) - len(acts["blind"][g]) for g in games}
        cells[f"{rule}@{tn}"] = {"sfg": summ(D["sfg"], games), "fail": summ(D["fail"], games), "sfg_distinct": summ(dist, games),
                                 "levels": {f"{p}:{f}": v for (p, f), v in lev.items()}, "attributable": att}
    out["cells"] = cells
    out["exposure"] = {t: {"total": len(v), "distinct": len(set(v)), "games": len({g for g, _ in v})} for t, v in piv.items()}
    # stress arm: first state of each arrival, inserted take first, own-list rule with greedy fallback otherwise
    by = defaultdict(list)
    for s in states:
        by[s["split"], s["game_id"]].append(s)
    D, ins = {k: {} for k in ("sfg", "fail")}, 0
    for g, ss in by.items():
        prev = None
        for s in sorted(ss, key=lambda r: r["t"]):
            k, new = s["history_text"].count("You arrive at"), False
            new, prev = k != prev, k
            T = [c for c in s["stress"] if sfg(c)]
            if not (new and T):
                continue
            ins += 1
            thr, e = cal["common"][fold(g[1])], {}
            for p in ("aware", "blind"):
                x = get(s, T[0], p)
                e[p] = T[0] if x is not None and x > thr else s["cands"][pick("pv", s["cands"], [get(s, c, p) for c in s["cands"]], thr, None)]
            D["sfg"][g] = D["sfg"].get(g, 0) + sfg(e["aware"]) - sfg(e["blind"])
            D["fail"][g] = D["fail"].get(g, 0) + (not e["aware"]["works"]) - (not e["blind"]["works"])
    out["stress"] = {"insertions": ins, "games": len(D["sfg"]), **{k: summ(v, sorted(v)) for k, v in D.items()}}
    return out


def compare(a, d):
    """Largest deviations from the frozen output; counts and estimates must match exactly, p and intervals up to simulation."""
    bad, dp, dci = [], 0.0, 0.0
    ck = lambda n, x, y: None if (x == y or (isinstance(x, float) and y is not None and abs(x - y) < 1e-9)) else bad.append([n, x, y])
    ck("missing", a["missing"], d["G0"]["natural_scores_missing"]); ck("expected", a["expected"], d["G0"]["natural_scores_expected"])
    ck("G0", a["G0_pass"], d["G0"]["pass"]); ck("G2", a["G2_auc"], d["G2"]["auc_blind"])
    ck("G2n", a["G2_n"], [d["G2"]["n_working_goal"], d["G2"]["n_sfg"]])
    for f in (0, 1):
        ck("thr", a["thresholds"]["common"][f], d["thresholds"]["stress"][str(f)])
        ck("thrn", a["thresholds"]["natcal"][f], d["thresholds"]["natural"][str(f)])
    for t, e in a["exposure"].items():
        ck("exp" + t, [e["total"], e["distinct"], e["games"]], [d["exposure"][t][k] for k in ("pivotal_total", "pivotal_distinct", "games_with_any")])
    pairs = [(a["stress"][k], d["stress"]["aware_minus_blind_" + k], "stress:" + k) for k in ("sfg", "fail")]
    ck("ins", [a["stress"]["insertions"], a["stress"]["games"]], [d["stress"]["insertions"], d["stress"]["games_with_insertion"]])
    for c, v in a["cells"].items():
        pairs += [(v[k], d["rules"][c]["aware_minus_blind"][k], c + ":" + k) for k in ("sfg", "fail", "sfg_distinct")]
        ck(c + "att", v["attributable"], [d["rules"][c]["attributable"][k] for k in ("aware_fails_blind_works", "blind_fails_aware_works")])
        for k, x in v["levels"].items():
            p, f = k.split(":")
            ck(c + k, x if abs(x - d["rules"][c]["levels_per_episode"][p][f]) > 1e-9 else 0, 0)
    for x, y, n in pairs:
        ck(n, [x["mean"], x["nonzero"]], [x["mean"] if abs(x["mean"] - y["mean_per_episode"]) < 1e-9 else y["mean_per_episode"], y["games_nonzero"]])
        dp = max(dp, abs(x["p"] - y["p_signflip"]))
        dci = max([dci] + [abs(u - v) for k in ("ci95", "ci90") for u, v in zip(x[k], y[k])])
    return {"mismatches": bad, "max_abs_p_difference": dp, "max_abs_interval_endpoint_difference": dci}


if __name__ == "__main__":
    runs, dec, out = map(Path, sys.argv[1:4])
    states = [r for r in map(json.loads, gzip.open("data/natcons/natural_states_v1.jsonl.gz", "rt")) if r["pop"] == "nolist"]
    frozen = json.loads(dec.read_text())["models"]
    res = {"label": "POST HOC CHECK: independent recomputation of the frozen no-list readout", "states": len(states), "models": {}}
    for m in MODELS:
        r = run(m, states, runs)
        r["versus_frozen"] = compare(r, frozen[m]["nolist"])
        res["models"][m] = r
        print(m, json.dumps(r["versus_frozen"]), r["cells"]["pv@common"]["sfg"], r["exposure"]["common"])
    out.write_text(json.dumps(res, indent=1) + "\n")
