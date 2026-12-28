"""Exploratory archive replay. Run with Python 3.11+ and NumPy."""
from collections import Counter
from itertools import product
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
RULES = {90: "favorable", 50: "random", 10: "reversed"}
MODELS = ("Gemma-4-31B-it", "Qwen3.8-27B")
MODES = ("off", "on")


def load(panel):
    with (ROOT / (panel + ".csv")).open() as f:
        rows = [{k: (float if k in ("score", "mass", "delta", "seconds") else int)(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]
    assert len(rows) == 768
    assert all(r["model"] in (0, 1) and r["strict"] in (-1, 0, 1) and
               (r["ended"] or not r["strict"]) for r in rows)
    return [[r for r in rows if r["model"] == m] for m in (0, 1)]


def stats(xs):
    a = np.array(xs, dtype=float)
    return dict(n=len(xs), mean=float(a.mean()), total=float(a.sum()),
                **dict(zip(("min", "p50", "p90", "p95", "p99", "max"),
                           np.quantile(a, [0, .5, .9, .95, .99, 1]).tolist())))


def counts(rows):
    return dict(n=len(rows), valid=sum(bool(r["strict"]) for r in rows),
                yes=sum(r["strict"] == 1 for r in rows),
                no=sum(r["strict"] == -1 for r in rows),
                truncated=sum(1-r["ended"] for r in rows),
                nonliteral_complete=sum(r["ended"] and not r["strict"] for r in rows))


def rank(pair, law):
    a, b = pair
    if None in pair:
        return "unresolved"
    if a == b:
        return "tie"
    if law == 50:
        return "target_higher" if a > b else "other_higher"
    return "correct" if (a > b) == (law == 90) else "inverted"


def accuracy(rows):
    n = len(rows)
    valid = sum(bool(r["strict"]) for r in rows)
    correct = sum(r["correct"] for r in rows)
    return dict(**counts(rows), correct=correct, all_accuracy=correct/n,
                valid_accuracy=correct/valid if valid else None,
                possible_accuracy=[correct/n, (correct+n-valid)/n])


def length(rows):
    keys = ["prompt", "tokens", "visible_tokens", "visible_chars"]
    if "seconds" in rows[0]:
        keys.append("seconds")
    return {key: stats([r[key] for r in rows if r[key] >= 0]) for key in keys}


def forecast(rows):
    houses = range(48)
    grid = list(product(houses, (90, 10), (1, 0)))
    by = {(r["house"], r["rule"], r["target"], r["on"]): r for r in rows}
    assert len(by) == len(rows) == 384
    for r in rows:
        r["correct"] = int(r["strict"] == (1 if (r["rule"] == 90) == r["target"] else -1))
        assert r["ended"] and 0 < r["tokens"] <= 16384 and r["seconds"] > 0
    pairs = [(by[(*key, 0)], by[(*key, 1)]) for key in grid]
    assert all(a["prompt"] == b["prompt"]+2 for a, b in pairs)
    result = {}
    for mode, name in enumerate(MODES):
        group = [p[mode] for p in pairs]
        result[name] = dict(**accuracy(group), lengths=length(group),
                            generated_above_128=sum(r["tokens"] > 128 for r in group),
                            visible_share=sum(r["visible_tokens"] for r in group)/sum(r["tokens"]-1 for r in group))
        for law in (90, 10):
            ranking = Counter(rank([by[h, law, t, mode]["strict"] or None for t in (1, 0)], law)
                              for h in houses)
            result[name][RULES[law]] = dict(**accuracy([r for r in group if r["rule"] == law]),
                                            ranking=ranking,
                                            both_correct_possible=sum(
                                                all(by[h, law, t, mode]["correct"] or
                                                    not by[h, law, t, mode]["strict"] for t in (1, 0))
                                                for h in houses))
    draw = np.random.default_rng(271248).integers(0, 48, (10000, 48))
    def paired(values):
        house = np.array(values).reshape(48, 4).mean(1)
        ci = np.quantile(house[draw].mean(1), [.025, .975])
        return dict(estimate=float(house.mean()), ci95=ci.tolist())
    result["on_minus_off"] = {k: paired([b[k]-a[k] for a, b in pairs])
                              for k in ("tokens", "seconds", "correct")}
    result["off_longer_fraction"] = paired([a["tokens"] > b["tokens"] for a, b in pairs])
    result["off_vs_on"] = Counter(
        ("literal" if a["strict"] else "nonliteral") + "/" +
        ("longer" if a["tokens"] > b["tokens"] else "shorter" if a["tokens"] < b["tokens"] else "equal") + "/" +
        ("slower" if a["seconds"] > b["seconds"] else "faster" if a["seconds"] < b["seconds"] else "equal")
        for a, b in pairs)
    return result


def immediate(rows):
    by = {(r["house"], r["rule"], r["target"], r["success"]): r for r in rows}
    assert len(by) == len(rows) == 384
    assert all(0 < r["mass"] <= 1.000001 and r["delta"] <= .01 and 0 < r["tokens"] <= 128 for r in rows)
    result = dict(**counts(rows), lengths=length(rows), mass=stats([r["mass"] for r in rows]),
                  max_logprob_difference=max(r["delta"] for r in rows))
    for law, name in RULES.items():
        group = [r for r in rows if r["rule"] == law]
        out = result[name] = dict(**counts(group), mass=stats([r["mass"] for r in group]))
        if law != 50:
            cross = Counter()
            for r in group:
                right = 1 if ((law == 90) == r["target"]) == r["success"] else -1
                r["correct"] = int(r["strict"] == right)
                sign = right*r["score"]
                score = "correct" if sign > 0 else "wrong" if sign < 0 else "tie"
                reply = "correct" if r["correct"] else "wrong" if r["strict"] else "unresolved"
                cross[score + "/" + reply] += 1
            out["literal"] = accuracy(group)
            out["classification_score_by_reply"] = cross
        for method in ("success", "inverted_failure", "paired"):
            def value(h, t, field):
                s, f = [by[h, law, t, p][field] for p in (1, 0)]
                used = [s] if method == "success" else [-f] if method == "inverted_failure" else [s, -f]
                return None if field == "strict" and 0 in used else sum(used)/len(used)
            cross = Counter()
            report = out[method] = {}
            for field in ("score", "strict"):
                values = [[value(h, t, field) for t in (1, 0)] for h in range(32)]
                ranks = [rank(pair, law) for pair in values]
                if field == "score":
                    score_ranks = ranks
                else:
                    cross.update(a + "/" + b for a, b in zip(score_ranks, ranks, strict=True))
                gaps = [a-b for a, b in values if None not in (a, b)]
                utility = [((law if j == 0 else 100-law)/100 if x is not None and x > 0 else .5)
                           for pair in values for j, x in enumerate(pair)]
                report[field] = dict(ranks=Counter(ranks), resolved_mean_gap=sum(gaps)/len(gaps) if gaps else None,
                                     zero_cutoff_payoff=sum(utility)/len(utility))
            report["rank_score_by_reply"] = cross
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation by running without -O")
    metrics = {panel: {name: analyze(group) for name, group in zip(MODELS, load(panel), strict=True)}
               for panel, analyze in [("forecast", forecast), ("immediate", immediate)]}
    print(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
