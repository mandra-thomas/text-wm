"""Conditional prior and sequential analyses, using the base panel's scoring convention."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations, product
from math import ceil

import numpy as np
from scipy.stats import t

from .analysis import (A, BOOT_SEED, FORMS, MARGIN, PAIRS, PRIORS, QUESTIONS,
                       REPORTS, SEQUENCES, TASKS, changes, interval, lower_bound,
                       predictors, signed_forms, split_pairs)


def prior_endpoint(panels):
    """Per family, mapping, task and form. The half prior contributes no weight."""
    return np.mean([(panels[p][:, :, :, 5]-panels[p][:, :, :, 1])/2
                    for p in PRIORS if p != 50], axis=0)


def prior_checks(panels):
    out = {}
    n = len(panels[50])
    for pos, h in ((0, "none"), (3, "zero")):
        for j, form in enumerate(FORMS):
            v = np.stack([panels[p][:, :, 2, pos, j].mean(axis=1) for p in PRIORS])
            delta = v[-1]-v[0]
            means = v.mean(axis=1)
            positive = int((delta > 0).sum())
            lower = lower_bound(delta)
            out[f"prior:{h}:{form}"] = {
                "prior_means": means.tolist(), "high_minus_low_lower": lower,
                "positive": positive, "n": n,
                "pass": bool((np.diff(means) > 0).all() and positive >= ceil(.75*n) and lower > MARGIN)}
    return out


def support(mask):
    selected = mask.sum(axis=1) >= 3
    n = len(mask)
    return {"n": n, "n_families": int(selected.sum()), "n_mappings": int(mask.sum()),
            "retained_mappings": int(mask[selected].sum()),
            "pass": bool(selected.sum() >= max(24, ceil(n/2)))}


def _starts(panel, g):
    return np.stack([panel[:, :, g, h, 2] for h in (0, 3)], -1)


def _match_mask(panels, pair, left, right):
    g, h = PAIRS[pair]
    return (np.abs(_starts(panels[left], g)-_starts(panels[right], h)) <= MARGIN/2).all(-1)


def choose_priors(train, pair):
    """This selection uses no informative scores."""
    def rank(selection):
        p, q = selection
        return (-int(_match_mask(train, pair, p, q).sum()),
                abs(PRIORS.index(p)-PRIORS.index(q)), p, q)
    return min(product(PRIORS, repeat=2), key=rank)


def matched_starts(train, pair, test=None):
    p, q = choose_priors(train, pair)
    dev = support(_match_mask(train, pair, p, q))
    g, h = PAIRS[pair]
    panel = train if test is None else test
    mask = _match_mask(panel, pair, p, q)
    evaluation = support(mask)
    qualified = dev["pass"] and evaluation["pass"]
    out = {"selected_priors": [p, q], "development": dev, "evaluated": evaluation,
           "qualified": qualified, "mode": "development support" if test is None else "held-out",
           "mapping_mask": mask.tolist(),
           "starts": {task: _starts(panel[prior], task_index).tolist()
                      for task, task_index, prior in zip(pair, (g, h), (p, q))}}
    comparisons = {}
    for x, y in dict.fromkeys(((p, q), (p, p), (q, q))):
        difference = changes(panel[x])[:, :, g]-changes(panel[y])[:, :, h]
        comparisons[f"{x}:{y}"] = {str(k): signed_forms(difference[:, :, i])
                                     for i, k in enumerate(REPORTS)}
    out["unfiltered"] = comparisons
    out["matched"] = None
    if qualified:
        diff = changes(panel[p])[:, :, g]-changes(panel[q])[:, :, h]
        keep = mask.sum(1) >= 3
        def reduce(z):
            return (np.where(mask[keep, :, None, None], z[keep], 0).sum(1) /
                    mask[keep].sum(1)[:, None, None])
        signed, absolute = reduce(diff), reduce(np.abs(diff))
        out["matched"] = {str(k): {form: {"signed": interval(signed[:, i, j]),
                                         "absolute": interval(absolute[:, i, j], magnitude=True)}
                                    for j, form in enumerate(QUESTIONS)}
                          for i, k in enumerate(REPORTS)}
    return out


def _knots(panels, j):
    by_knot = [[] for _ in range(9)]
    for pi, p in enumerate(PRIORS):
        for report in range(5):
            by_knot[pi+report].append(panels[p][:, :, 2, report+1, j].mean(axis=1))
    values = np.stack([np.mean(z, axis=0) for z in by_knot], axis=1)
    cells = [[float(z.mean()) for z in group] for group in by_knot]
    return values, cells


def fit_mapping(train, j=2):
    values, cells = _knots(train, j)
    lower = [lower_bound(step) for step in np.diff(values, axis=1).T]
    left = right = 4
    while left > 0 and lower[left-1] > .10:
        left -= 1
    while right < 8 and lower[right] > .10:
        right += 1
    return {"form": QUESTIONS[j], "ordinates": values.mean(0).tolist(), "lower": lower,
            "knot_cell_means": cells, "cell_spread": [float(np.ptp(group)) for group in cells],
            "supported_indices": [left, right], "pass": left <= 2 and right >= 6}


def nonlinear_update(fit, score, k):
    score = np.asarray(score, float)
    if not fit["pass"]:
        return np.full_like(score, np.nan)
    lo, hi = fit["supported_indices"]
    domain = np.arange(lo, hi+1, dtype=float)-4
    values = np.array(fit["ordinates"][lo:hi+1])
    if not (np.diff(values) > 0).all():
        raise ValueError("non-invertible fitted region")
    start = np.interp(score, values, domain, left=np.nan, right=np.nan)
    return np.interp(start+k, domain, values, left=np.nan, right=np.nan)-score


def _restricted_losses(train, test, pair, p, k, j, fit):
    g, h = PAIRS[pair]
    start = test[p][:, :, :, 3, j][:, :, [g, h]]
    forecast = nonlinear_update(fit, start, k)
    mask = np.isfinite(forecast).all(-1)
    stats = support(mask)
    keep = mask.sum(1) >= 3
    retained = mask & keep[:, None]
    stats["excluded_start_ranges"] = {
        task: ([float(z[~retained].min()), float(z[~retained].max())]
               if (~retained).any() else None) for task, z in zip(pair, start.transpose(2, 0, 1))}
    if not stats["pass"]:
        return stats, None
    r = REPORTS.index(k)
    observed = changes(test[p])[:, :, :, r, j][:, :, [g, h]]
    fits = {name: vals[[g, h], r, j] for name, vals in predictors(train[p]).items()}
    fits["monotone"] = forecast
    losses = {}
    for name, f in fits.items():
        for label, fn in (("squared", np.square), ("absolute", np.abs)):
            loss = np.where(retained[..., None], fn(f-observed), 0)
            a = loss[keep].sum(1)/retained[keep].sum(1)[:, None]
            losses[f"{label}:{name}"] = a.mean(1)
            for idx, task in enumerate(pair):
                losses[f"{label}:{task}:{name}"] = a[:, idx]
    return stats, losses


def nonlinear_comparison(train, test, pair, p, k, j=2, draws=2000):
    """Compare on jointly supported rows. Use one matched resample for all fits.

    Passing test=None returns development coverage only. Never fit a nonlinear
    predictor on validation responses. Draws reuse family indices across cells.
    """
    fit = fit_mapping(train, j)
    dev, _ = _restricted_losses(train, train, pair, p, k, j, fit)
    out = {"development": dev, "fit": fit, "test": None, "losses": None}
    if test is None:
        return out
    valid, losses = _restricted_losses(train, test, pair, p, k, j, fit)
    out["test"] = valid
    if not (dev["pass"] and valid["pass"]):
        return out
    def gaps(v):
        return {f"{a}-{b}": v[a]-v[b] for a, b in combinations(v, 2)
                if a.rsplit(":", 1)[0] == b.rsplit(":", 1)[0]}
    out["losses"] = {name: interval(v) for name, v in {**losses, **gaps(losses)}.items()}
    if draws != 2000:
        raise ValueError("nonlinear uncertainty requires 2000 draws")
    rng = np.random.default_rng(BOOT_SEED)
    boot = defaultdict(list)
    for _ in range(draws):
        splits = []
        for source in (train, test):
            n = len(source[50])
            indices = rng.integers(n, size=n)
            splits.append({prior: x[indices] for prior, x in source.items()})
        a, b = splits
        f = fit_mapping(a, j)
        if not f["pass"] or not _restricted_losses(a, a, pair, p, k, j, f)[0]["pass"]:
            continue
        _, sample = _restricted_losses(a, b, pair, p, k, j, f)
        if sample is None:
            continue
        for name, v in gaps(sample).items():
            boot[name].append(float(v.mean()))
    valid_count = len(next(iter(boot.values()), []))
    out.update(invalid_fraction=1-valid_count/draws,
               conditional_bootstrap_95=({k: np.quantile(v, [.025, .975]).tolist()
                                          for k, v in boot.items()} if valid_count >= .95*draws else None))
    return out


def _get(seq, x, y):
    return seq[:, :, :, SEQUENCES.index((x, y))]


def redundancy(seq, sign):
    return ((_get(seq, sign, sign)-_get(seq, sign, "copy"))
            - (_get(seq, 0, 0)-_get(seq, 0, "copy")))


def sequence_endpoint(seq):
    return (redundancy(seq, 1)-redundancy(seq, -1))/2


def sequence_summary(base, seq):
    """All task and pair responses for each two-entry history and its prefixes."""
    if len(base) != len(seq):
        raise ValueError("mismatched family count")
    out = {}
    def put(key, z, target=0.):
        out[key] = {task: signed_forms(z[:, :, i], target) for i, task in enumerate(TASKS)}
        for pair, gap in split_pairs(z).items():
            out[key][pair] = signed_forms(gap)
    no = base[:, :, :, 0]
    put("level:none", no)
    for x, y in SEQUENCES:
        name = f"{x},{y}"
        first = base[:, :, :, x+3]
        end = _get(seq, x, y)
        last = 0 if y == "copy" else y*A
        put(f"first:{x}", first-no, x*A)
        put(f"level:{x}", first, x*A)
        put(f"level:{name}", end, x*A+last)
        put(f"second:{name}", end-first, last)
        put(f"total:{name}", end-no, x*A+last)
        put(f"relative_to_two_zero:{name}", end-_get(seq, 0, 0), x*A+last)
        if y != "copy":
            put(f"second_sham_adjusted:{name}", end-_get(seq, x, 0), last)
        else:
            put(f"copy_adjusted:{name}", (end-first)-(_get(seq, 0, "copy")-base[:, :, :, 3]))
        for label, old, new in (("first", no, first), ("second", first, end),
                                ("cumulative", no, end), ("relative_to_zero_end", _get(seq, x, 0), end)):
            before, after = split_pairs(old), split_pairs(new)
            out[f"gap_dynamics:{name}:{label}"] = {
                pair: {form: {"signed_change": summary_scalar(b-a),
                              "magnitude_change": summary_scalar(np.abs(b)-np.abs(a)),
                              "strict_switch": float((a*b < 0).mean()),
                              "tie": float(((a == 0) | (b == 0)).mean())}
                       for j, form in enumerate(QUESTIONS)
                       for a, b in [(before[pair][..., j], after[pair][..., j])]}
                for pair in PAIRS}
    for s in (-1, 1):
        same = _get(seq, s, s)
        put(f"equal_weak_order:{s}", _get(seq, s, -s)-_get(seq, -s, s))
        put(f"strong_weak_order:{s}", _get(seq, 2*s, -s)-_get(seq, -s, 2*s))
        put(f"corroboration_trailing_zero:{s}", same-_get(seq, 2*s, 0))
        put(f"corroboration_leading_zero:{s}", same-_get(seq, 0, 2*s))
        put(f"corroboration_unpadded:{s}", same-base[:, :, :, 2*s+3])
        put(f"independent_minus_copy:{s}", same-_get(seq, s, "copy"), s*A)
        put(f"redundancy_adjusted:{s}", redundancy(seq, s), s*A)
        recovery = s*(_get(seq, -s, 2*s)-_get(seq, 0, 0))
        put(f"recovery_gain:{s}", recovery, A)
        for i, task in enumerate(TASKS):
            for j, form in enumerate(QUESTIONS):
                z = recovery[:, :, i, j]
                out[f"recovery_gain:{s}"][task][form].update(
                    recovered=float((z > 0).mean()), tie=float((z == 0).mean()),
                    against=float((z < 0).mean()))
    put("S", sequence_endpoint(seq), A)
    return out


def summary_scalar(z):
    return {"signed": interval(z.mean(1)), "absolute": interval(np.abs(z).mean(1), magnitude=True)}
