"""Frozen family-level analysis functions for half-prior development measurements."""
from math import ceil, log, sqrt
from collections import defaultdict
import numpy as np
from scipy.stats import t
BASE=((),(-2,),(-1,),(0,),(1,),(2,))
FORMS=('success','failure')
LEVELS=(-2,-1,0,1,2)
TASKS=('A','B','N')
PRIORS=(50,)
REPORTS=(-2,-1,1,2)
MARGIN=log(1.5)
PAIRS={"AB":(0,1),"AN":(0,2),"BN":(1,2)}
def tensor(rows, prior=50, histories=BASE):
    """Pivot verified runner records. Check complete Cartesian support independently."""
    ids = sorted({r["family_id"] for r in rows})
    ix = {name: i for i, name in enumerate(ids)}
    if not ids or prior not in PRIORS:
        raise ValueError("empty or invalid panel")
    levels = np.full((len(ids), 5, 3, len(histories), 3), np.nan)
    for r in rows:
        if r["kind"] != "curve" or r["prior"] != prior:
            continue
        m = r["mapping"]
        f = FORMS.index(r["question"])
        if type(m) is not int or m not in range(5) or r["polarity"] != 1-2*f:
            raise ValueError("mapping or polarity drift")
        key = ix[r["family_id"]], m, TASKS.index(r["task"]), histories.index(tuple(r["history"])), f
        value = r["score"]["L_raw"] * r["polarity"]
        if np.isfinite(levels[key]) or not np.isfinite(value):
            raise ValueError("duplicate or invalid record")
        levels[key] = value
    levels[..., 2] = levels[..., :2].mean(-1)
    if not np.isfinite(levels).all():
        raise ValueError("missing family cells")
    return levels


def changes(x):
    """All four nonzero report-minus-zero changes, with no reweighting."""
    return x[:, :, :, [1, 2, 4, 5], :] - x[:, :, :, 3:4, :]


def split_pairs(x):
    """Match all task lines before taking absolute values."""
    pairs = {pair: x[:, :, g] - x[:, :, h] for pair, (g, h) in PAIRS.items()}
    if not np.allclose(pairs["AB"], pairs["AN"]-pairs["BN"], rtol=0, atol=1e-10):
        raise ArithmeticError("neutral partition failed")
    return pairs


def components(x):
    """Arrays for each estimand, preserving all within-family axes."""
    out = {"L:none": x[:, :, :, 0], "T": x[:, :, :, 3]-x[:, :, :, 0]}
    for i, k in enumerate(LEVELS, 1):
        out[f"L:{k}"] = x[:, :, :, i]
        d = out[f"D:{k}"] = x[:, :, :, i]-x[:, :, :, 3]
        u = out[f"U:{k}"] = x[:, :, :, i]-x[:, :, :, 0]
        if not np.allclose(u, out["T"]+d, rtol=0, atol=1e-10):
            raise ArithmeticError("transcript partition failed")
    return out


def primary_vectors(x):
    slots = {}
    for name, values in components(x).items():
        if name != "T" and name not in {f"D:{k}" for k in REPORTS}:
            continue
        for pair, z in split_pairs(values).items():
            slots[f"{pair}:{name}:signed"] = z.mean(axis=1)
            slots[f"{pair}:{name}:absolute"] = np.abs(z).mean(axis=1)
        if name != "T":
            for g, task in enumerate(TASKS):
                slots[f"{task}:{name}:response"] = values[:, :, g].mean(axis=1)
    if len(slots) != 42:
        raise ArithmeticError("wrong primary family")
    return slots


def lower_bound(x):
    n = len(x)
    return float(np.mean(x)-t.ppf(.95, n-1)*np.std(x, ddof=1)/sqrt(n))


def mass_checks(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] == "curve":
            groups[f"{row['prior']}:{row['task']}:{row['question']}"].append(row["score"]["mass"])
    out = {}
    for key, vals in groups.items():
        m = np.array(vals)
        if not np.isfinite(m).all() or m.min() < 0 or m.max() > 1+1e-12:
            raise ValueError("invalid mass")
        count = int((m >= .5).sum())
        out[key] = {"n": m.size, "median": float(np.median(m)), "above_floor": count,
                    "pass": bool(np.median(m) >= .8 and count >= ceil(.95*m.size))}
    return out


def control_checks(rows, kind, n=48):
    checks = {}
    for truth in (0, 1):
        for form in (FORMS if kind == "settled" else ("new", "copied")):
            part = [r for r in rows if r["kind"] == kind and r["question"] == form and r["truth"] == truth]
            if len(part) != n or len({r["family_id"] for r in part}) != n:
                raise ValueError("incomplete or duplicate control group")
            correct = sum(r["score"]["L_raw"]*r["polarity"]*(2*truth-1) > 0 for r in part)
            valid = sum(r["score"]["mass"] >= .5 for r in part)
            checks[f"{kind}:{truth}:{form}"] = dict(n=n, correct=int(correct), mass_supported=int(valid),
                **{"pass": bool(correct >= ceil(43*n/48) and valid >= ceil(.95*n))})
    return checks


def neutral_checks(x):
    n = len(x)
    out = {}
    for k in (-2, 2):
        gain = np.sign(k)*(x[:, :, 2, k+3, :2]-x[:, :, 2, 3, :2]).mean(1)
        for j, form in enumerate(FORMS):
            count, limit = int((gain[:, j] > 0).sum()), lower_bound(gain[:, j])
            out[f"neutral:{k}:{form}"] = dict(n=n, positive=count, lower=limit,
                **{"pass": count >= ceil(.75*n) and limit > MARGIN})
        both = int((gain > 0).all(axis=1).sum())
        out[f"neutral:{k}:both"] = {"n": n, "positive": both, "pass": both >= ceil(.75*n)}
    return out
