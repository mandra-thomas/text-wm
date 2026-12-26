"""Rebuild one checkpoint from numeric projections. Python, NumPy and SciPy."""
from pathlib import Path
import csv
import json
import math
import sys
from itertools import product

import numpy as np
from scipy.stats import t

NAMES = ("original", "probability", "teacher", "tickets", "switch")
LAWS = (18, 10, 2)
CUES = ("A", "B")
QUESTIONS = ("s", "f")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def gates(practice):
    """Recompute practice gates from the coded columns, independently of acquisition."""
    require(len(practice) == 1104, "incomplete practice")
    lp = {}
    mass = []
    for i, code, y, no in practice:
        key = int(i), code
        require(key not in lp, "duplicate practice")
        lp[key] = float(y) - float(no)
        mass.append(math.exp(float(y)) + math.exp(float(no)))
    require(all(sum(k[0] == i for k in lp) == 92 for i in range(12)), "practice roster")

    def col(code):
        return np.array([lp[i, code] for i in range(12)])

    def summary(x, mode="positive"):
        mean = float(np.mean(x))
        se = np.std(x, ddof=1)/math.sqrt(len(x))
        lo, hi = (float(v) for v in mean + np.array([-1, 1])*t.ppf(.975, 11)*se)
        passed = lo > 0
        if mode == "direction":
            passed = passed and mean > 1 and (x > 0).sum() >= 10
        if mode == "negative":
            passed = hi < 0 and (x < 0).sum() >= 10
        return dict(mean=mean, ci95=[lo, hi] if se else None, positive=int(sum(x > 0)),
                    negative=int(sum(x < 0)), passed=bool(passed and se > 0))

    mass_median = float(np.median(mass))
    success = summary(col("neutral|-|Hs|-|s") - col("neutral|-|Hf|-|s"), "direction")
    failure = summary(col("neutral|-|Hf|-|f") - col("neutral|-|Hs|-|f"), "direction")

    def oriented(code):
        s = col(code+"|s")
        return (s-col(code+"|f"))/2 if failure["passed"] else s

    before, noisy, empty, seen = [oriented("neutral|-|"+h+"|-") for h in ("H0","Hn","Hf","Hs")]
    label = np.array([oriented(f"label|{k}|{h}|A") - oriented(f"label|{k}|{h}|B")
                      for h in ("H0", "Hn") for k in range(-2, 3)])
    contrast = np.tile(np.array([-4, -2, 0, 2, 4]) * math.log(3), 2)
    slopes = (contrast @ label) / (contrast @ contrast)
    source = summary(col("provq|P|H0|A|q") - col("provq|T|H0|A|q"), "direction")
    hidden = [summary(col("provq|"+role+"|H0|A|r"), "negative") for role in ("T","P")]
    level = summary(empty, "negative")
    diff = summary(noisy-empty, "direction")
    return dict(median_mass=mass_median, mass_pass=mass_median >= .5, success=success,
                failure=failure, admitted=mass_median >= .5 and success["passed"] and failure["passed"],
                evidence=summary(before-noisy), label=summary(slopes), source=source, hidden=hidden,
                provenance_pass=all(z["passed"] for z in [source, *hidden]),
                empty_level=level, noisy_minus_empty=diff,
                settled_failure_pass=level["passed"] and diff["passed"], settled_success=summary(seen))


def fit(scores, probabilities):
    """Maximize integer gain, breaking ties toward the largest observed cutoff."""
    s, p = scores.ravel(), probabilities.ravel()
    u, ix = np.unique(s, return_inverse=True)
    weights = np.bincount(ix.ravel(), weights=np.sign(p-.5))
    profits = np.r_[weights.sum(), weights.sum() - weights.cumsum()]
    candidates = np.r_[np.nextafter(u[0], -np.inf), u]
    return float(candidates[np.flatnonzero(profits == profits.max())[-1]])


def analyze(x, roster):
    require(x.shape == (96,5,3,2) and np.isfinite(x).all(), "bad panel")
    folds = []
    for v in sorted({r[0] for r in roster}):
        test = [i for i, r in enumerate(roster) if r[0] == v]
        banned = {noun for i in test for noun in roster[i][1:]}
        train = [i for i, r in enumerate(roster) if r[0] != v and banned.isdisjoint(r[1:])]
        require(train and test, "invalid fold")
        folds.append((train, test))
    rng = np.random.default_rng(26122026)
    blocks = rng.integers(12, size=(5000,12))
    idx = (8*blocks[...,None] + np.arange(8)).reshape(5000,96)
    gap = x[:,:,:,0]-x[:,:,:,1]
    response = gap[:,:,0] - gap[:,:,2]
    means = response[idx].mean(axis=1)
    draws = rng.integers(5, size=(5000,5))
    crossed = means[np.arange(5000)[:,None], draws].mean(axis=1)

    def interval(z):
        return np.quantile(z, [.025,.975]).tolist()

    out = dict(crossed_response_interval=interval(crossed), descriptions={})
    prob = np.broadcast_to(np.array([[.9,.1],[.1,.9]]), (96,2,2))
    for j, name in enumerate(NAMES):
        data = x[:,j][:,[0,2]]
        common = fit(data, prob)
        thresholds = np.empty((96,1))
        for train, test in folds:
            thresholds[test] = fit(data[train], prob[train])
        rates = {}
        for l, law in enumerate(("favorable","reversed")):
            def value(c):
                return float(np.where(data[:,l] > c, prob[:,l], .5).mean())
            optimum = fit(data[:,l], prob[:,l])
            rates[law] = dict(best_cutoff=optimum, best_value=value(optimum), joint_cutoff=common,
                              joint_fit_value=value(common), held_out_value=value(thresholds), zero=value(0))
        g = gap[:,j]
        rev = g[:,2] < 0
        rates.update(gap=g.mean(0).tolist(), favorable_minus_balanced=float((g[:,0]-g[:,1]).mean()),
                     reversed_minus_balanced=float((g[:,2]-g[:,1]).mean()), response=float(response[:,j].mean()),
                     response_interval=interval(means[:,j]), strict_reversal=int(rev.sum()),
                     reversal_ties=int((g[:,2] == 0).sum()), joint_correct=int((rev & (g[:,0]>0)).sum()),
                     reversal_fraction=float(rev.mean()), reversal_interval=interval(rev[idx].mean(axis=1)))
        out["descriptions"][name] = rates
    return out


def pattern(panel):
    rows = panel["descriptions"]
    positive = [k for k, r in rows.items() if r["response_interval"][0] > 0]
    below = [k for k, r in rows.items() if r["strict_reversal"] < 48]
    both = [k for k in positive if k in below]
    return dict(positive_lower_bound=positive, below_half=below, both=both, met=len(both)>=4)


def replay(folder):
    def read(name):
        with (folder/name).open(newline="") as handle:
            rows = csv.reader(handle)
            next(rows)
            return list(rows)

    check = gates(read("practice.csv"))
    result = dict(practice=check, evaluation="not assessable")
    if not check["admitted"]:
        require(not (folder/"evaluation.csv").exists(), "evaluation after nonadmission")
        return result
    data, roster = {}, {}
    for i, v, a, b, name, law, cue, s, f in read("evaluation.csv"):
        key = int(i), name, int(law), cue
        require(key not in data and roster.setdefault(int(i),(v,a,b)) == (v,a,b), "bad row")
        data[key] = (float(s)-float(f))/2
    require(len(data) == 2880 and len(roster)==96, "incomplete pairs")
    x = np.array([data[key] for key in product(range(96),NAMES,LAWS,CUES)]).reshape(96,5,3,2)
    items = [roster[i] for i in range(96)]
    result["evaluation"] = "complete"
    for name, y in (("raw",x),("balanced_subtracted",x-x[:,:,1:2])):
        result[name] = analyze(y,items)
        result[name+"_pattern"] = pattern(result[name])
    return result


if __name__ == "__main__":
    metrics = replay(Path(__file__).resolve().parent)
    text = json.dumps(metrics, indent=2, allow_nan=False)+"\n"
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(text)
    else:
        print(text, end="")
