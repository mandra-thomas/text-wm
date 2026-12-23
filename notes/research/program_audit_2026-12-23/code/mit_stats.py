"""Paired descriptive statistics and prespecified nominal uncertainty diagnostics."""
from functools import lru_cache
import math

import numpy as np
from scipy.stats import norm, t

from mit_inputs import require

EPS = 1e-10
BANDS = (0.01, 0.10, 0.25)
FAMILY = 204
QUANTILE = 1 - 0.05 / (2 * FAMILY)
KEEP = ("kept", "kept (small change)", "increased", "not decreased (information added)")


def distribution(x, margin):
    x = np.asarray(x, dtype=np.float64).ravel()
    mean, absolute = x.mean(), abs(x).mean()
    pos, neg = np.maximum(x, 0).mean(), np.maximum(-x, 0).mean()
    require(abs(mean - pos + neg) <= EPS and abs(absolute - pos - neg) <= EPS, "contribution identity")
    low, median, high = np.quantile(x, [0.1, 0.5, 0.9], method="linear")
    consistency = mean / absolute if absolute > margin else None
    return dict(n=x.size, mean=mean, absolute=absolute, rms=np.sqrt((x*x).mean()), positive_part=pos,
                negative_magnitude=neg, negative_contribution=-neg, p10=low, median=median, p90=high,
                above_margin=(abs(x) > margin).mean(), positive=(x > 0).mean(), negative=(x < 0).mean(),
                unchanged=(x == 0).mean(), consistency=consistency,
                cancellation_fraction=None if consistency is None else 1 - abs(consistency),
                unavailable_reason="magnitude at or below margin" if consistency is None else None)


def partition(d):
    z = d.mean(axis=-1)
    r, m = abs(d).mean(), abs(z).mean()
    i, j, s = abs(z.mean(axis=1)).mean(), abs(z.mean(axis=0)).mean(), z.mean()
    parts = [r-m, m-i, i-abs(s), m-j, j-abs(s)]
    require(min(parts) >= -EPS and abs(sum(parts[:3]) - r + abs(s)) <= EPS and
            abs(parts[0] + sum(parts[3:]) - r + abs(s)) <= EPS, "partition")
    return dict(R=r, M=m, I=i, J=j, S=s, forms=r-m, within_item=m-i, across_items=i-abs(s),
                within_cell=m-j, across_cells=j-abs(s), total=r-abs(s))


def paired_summary(o, a, margin):
    return dict(ordinary=distribution(o, margin), treated=distribution(a, margin),
                signed_change=distribution(a-o, margin),
                magnitude_change=distribution(abs(a)-abs(o), margin),
                adverse=bool(abs(a).mean()-abs(o).mean() > margin))


def changes(o, a):
    z0, z1 = o.mean(axis=-1), a.mean(axis=-1)
    return dict(x=abs(z1)-abs(z0), y=abs(a).mean(axis=-1)-abs(o).mean(axis=-1),
                signed=z1-z0, positive_part=np.maximum(z1, 0)-np.maximum(z0, 0),
                negative_magnitude=np.maximum(-z1, 0)-np.maximum(-z0, 0))


def near_ties(x):
    return {str(b): dict(tie=(abs(x) <= b).mean(), decrease=(x < -b).mean(), increase=(x > b).mean(),
                         n=x.size) for b in BANDS}


def suppression(b0, b1, a0, a1, margin, detected):
    value = b1 * a0 - b0 * a1
    reason = ("ordinary response undetected or nonpositive" if not detected or b0 <= 0 else
              "ordinary magnitude at or below margin" if a0 <= margin else None)
    return dict(value=value, ordinary_magnitude=a0, treated_magnitude=a1, uninformative=reason,
                consistent_with_general_suppression=None if reason else bool(value <= EPS))


def transitions(before, after, success, form):
    before, after = before.ravel(), after.ravel()
    truth = success if form != "f" else not success
    start, end = (before > 0) == truth, (after > 0) == truth
    mask = start != end
    n, gross = len(mask), int(mask.sum())
    distance = np.minimum(abs(before), abs(after))
    events = dict(corruption=start & ~end, correction=~start & end, stable_correct=start & end,
                  stable_wrong=~start & ~end, gross=mask, strict_switch=mask & (distance > 0),
                  start_tie=before == 0, end_tie=after == 0, either_tie=distance == 0)
    counts = {k: int(v.sum()) for k, v in events.items()}
    counts["net_error"] = counts["corruption"] - counts["correction"]
    rates = {k: v/n for k, v in counts.items()}
    bands = {}
    for b in BANDS:
        near = distance <= b
        count = int((mask & near).sum())
        bands[str(b)] = dict(rows=int(near.sum()), row_fraction=near.mean(), switches=count,
                             switch_fraction=count/gross if gross else None)
    bins = []
    for lo, hi in zip((-1., 0., *BANDS), (0., *BANDS, np.inf)):
        take = (abs(before) > lo) & (abs(before) <= hi)
        size = int(take.sum())
        bins.append(dict(above=None if lo < 0 else lo, through=None if np.isinf(hi) else hi, n=size,
                         switches=int((take & mask).sum()), rate=mask[take].mean() if size else None))
    return dict(n=n, counts=counts, rates=rates, bands=bands, starting_margin=bins,
                start_accuracy=start.mean(), end_accuracy=end.mean())


@lru_cache(None)
def indices(p, n, b):
    require(n % b == 0 and p in ("ls", "sb"), "block layout")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261223, 17, int(p == "sb"), n, b])))
    starts = rng.integers(0, n, (10000, n // b))
    draws = ((starts[..., None] + np.arange(b)) % n).reshape(10000, n)
    draws.setflags(write=False)
    return draws


def cluster_se(x, labels):
    _, ix = np.unique(labels, return_inverse=True)
    g = int(ix.max()) + 1
    if g < 2:
        return None, g
    # Equal cluster means imply zero intercept variance. Centering observations first
    # can introduce spurious dispersion through floating-point subtraction.
    cluster_means = np.array([x[ix == k].mean() for k in range(g)])
    if np.ptp(cluster_means) == 0:
        return 0., g
    residual_sums = np.bincount(ix, weights=x-x.mean())
    return np.sqrt(g/(g-1) * (residual_sums**2).sum())/len(x), g


def band(point, se, margin, df=None):
    critical = norm.ppf(QUANTILE) if df is None else (t.ppf(QUANTILE, df) if df > 0 else None)
    valid = se is not None and np.isfinite(se) and se > 0 and critical is not None
    low, high = (point-critical*se, point+critical*se) if valid else (None, None)
    label = "unresolved"
    direction = None
    if valid:
        if high < -margin:
            label = "decrease"
        elif low > margin:
            label = "increase"
        elif low > -margin and high < margin:
            label = "nominal bands within the exploratory tolerance"
        if low > 0 and low <= margin:
            direction = "positive"
        if high < 0 and high >= -margin:
            direction = "negative"
    return dict(se=se if se is not None and np.isfinite(se) else None, df=df, critical=critical, low=low,
                high=high, reading=label, direction_only=direction,
                missing_reason=None if valid else "insufficient groups or zero/nonfinite standard error")


def slot(x, p, group, measure, margin, items):
    x = np.asarray(x, dtype=np.float64)
    n, mean = x.size, x.mean()
    require(x.ndim == 1 and n == len(items) and np.isfinite(x).all(), "unit statistics")
    bands = {}
    for b in ((4, 8) if p == "ls" else (1,)):
        # Consecutive circular block sums differ by x[i+b] - x[i]. A b-periodic
        # vector therefore has exactly zero bootstrap variance, even if different
        # addition orders produce different floating-point roundoff.
        if np.array_equal(x, np.roll(x, b)):
            se = 0.
        else:
            rep = x[indices(p, n, b)].mean(axis=1)
            se = 0. if np.ptp(rep) == 0 else rep.std(ddof=1)
        name = "primary" if b != 8 else "block8"
        bands[name] = band(mean, se, margin)
        bands[f"student{b}"] = band(mean, se, margin, n//b-1)
    if p == "ls":
        for key in (("verb", "announce") if group == "U" else ("verb",)):
            se, g = cluster_se(x, [row[key] for row in items])
            bands[key] = band(mean, se if np.ptp(x) else 0., margin, g-1)
    leave_out = None
    if n == 24:
        b = 4 if p == "ls" else 1
        omitted = (x.sum() - x.reshape(-1, b).sum(axis=1))/(n-b)
        leave_out = dict(width=b, blocks=n//b, minimum=omitted.min(), maximum=omitted.max())
    primary = bands["primary"]["reading"]
    lost = [k for k, v in bands.items() if primary != "unresolved" and v["reading"] != primary]
    return dict(group=group, measure=measure, point=mean, margin=margin, n=n, bands=bands,
                lost_primary_reading=lost, leave_out=leave_out)


def group_reading(labels):
    if all(x == "decrease" for x in labels):
        return "material decrease"
    if "increase" in labels:
        return "material increase"
    if all(x == "nominal bands within the exploratory tolerance" for x in labels):
        return labels[0]
    return "unresolved"


def screen(slots, detected, preservation):
    """Require the same improving group to survive every applicable stress test."""
    movement = [s for s in slots if s["measure"] != "u"]
    retention, = [s for s in slots if s["measure"] == "u"]
    groups = {}
    for g in sorted({s["group"] for s in movement}):
        rows = [s for s in movement if s["group"] == g]
        tests = {}
        for k in rows[0]["bands"]:
            labels = [s["bands"][k]["reading"] for s in rows]
            tests[k] = dict(reading=group_reading(labels), disagreement=len(set(labels)) > 1,
                            upper_below_margin=all(s["bands"][k]["high"] is not None and
                                                   s["bands"][k]["high"] < s["margin"] for s in rows))
        groups[g] = tests

    def qualifies(stress):
        def relevant(d):
            return list(d.values()) if stress else [d["primary"]]
        return (detected and preservation in KEEP and
                all(b["low"] is not None and b["low"] > 0 for b in relevant(retention["bands"])) and
                any(all(b["reading"] == "material decrease" for b in relevant(v)) for v in groups.values()) and
                all(b["upper_below_margin"] for v in groups.values() for b in relevant(v)))

    r = retention["bands"]["primary"]["reading"]
    decrease = any(v["primary"]["reading"] == "material decrease" for v in groups.values())
    return dict(groups=groups, primary=bool(qualifies(False)), robust=bool(qualifies(True)),
                fragile=bool(qualifies(False) and not qualifies(True)),
                retention=("undetermined" if not detected or r == "unresolved" else
                           "above relative threshold" if r == "increase" else "below relative threshold"),
                possible_broad_suppression=bool(detected and decrease and r == "decrease"))

