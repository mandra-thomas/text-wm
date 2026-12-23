"""Evidence-response estimands. Families are the independent sampling units.

Score arrays have axes family, mapping, task, history, oriented question.
Question two is reversed on ingestion. The last channel is their mean.
"""
from __future__ import annotations

from itertools import combinations
from math import ceil, log, sqrt
from collections import defaultdict

import numpy as np
from scipy.stats import norm, t, skew

from .stimuli import BASE, FORMS, LEVELS, TASKS, SEQUENCES, PRIORS, oracle

A = log(3)
MARGIN = log(1.5)
QUESTIONS = (*FORMS, "combined")
REPORTS = (-2, -1, 1, 2)
PAIRS = {"AB": (0, 1), "AN": (0, 2), "BN": (1, 2)}
EVIDENCE = np.array(REPORTS) * A
ALPHA_K = {"base": (.04, 168), "extension": (.01, 8), "descriptive": (.05, 1)}
BOOT_SEED = 23012004
SIZE_SEED = 23012005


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


def classification(lo, hi, magnitude=False):
    if lo is None or hi is None:
        return "unresolved"
    if magnitude:
        return ("material magnitude" if lo > MARGIN else
                "small magnitude" if hi < MARGIN else "unresolved")
    if lo > MARGIN or hi < -MARGIN:
        return "material positive" if lo > 0 else "material negative"
    if -MARGIN < lo and hi < MARGIN:
        return ("small positive" if lo > 0 else "small negative" if hi < 0 else
                "bounded signed mean")
    if lo > 0 or hi < 0:
        return "positive direction only" if lo > 0 else "negative direction only"
    return "unresolved"


def interval(values, family="descriptive", magnitude=False):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("one finite number per family required")
    n = len(v)
    estimate = float(v.mean())
    alpha, count = ALPHA_K[family]
    sd = float(v.std(ddof=1)) if n > 1 else None
    lo = hi = None
    if n > 1 and np.ptp(v) > 0:
        half = float(t.ppf(1-alpha/(2*count), n-1) * sd/sqrt(n))
        lo, hi = estimate-half, estimate+half
        if magnitude:
            lo = max(0., lo)
    return dict(mean=estimate, n=n, sd=sd, lower=lo, upper=hi, family=family)


def summary(z, target=0.):
    """Describe a family by mapping array. Absolute movement precedes averaging."""
    error = z-target
    return {**interval(z.mean(axis=1)), "absolute": float(np.abs(z).mean()),
            "absolute_after_mappings": float(np.abs(z.mean(axis=1)).mean()),
            "signed_error": float(error.mean()), "absolute_error": float(np.abs(error).mean()),
            "squared_error": float(np.square(error).mean()), "target": float(target),
            "by_mapping": z.mean(axis=0).tolist()}


def signed_forms(z, target=0.):
    result = {form: summary(z[..., j], target) for j, form in enumerate(QUESTIONS)}
    result["combined"]["absolute_before_forms"] = float(np.abs(z[..., :2]).mean())
    return result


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


def primary_table(slots, family="descriptive", admitted=True, templates=None):
    """Preserve every planned slot, including on a failed or exploratory panel."""
    n = len(next(iter(slots.values())))
    boot = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1/n), size=2000)/n
    result = {}
    for name, values in slots.items():
        mag = name.endswith(":absolute")
        v = values[:, 2]
        row = interval(v, family, mag)
        row["form_means"] = values[:, :2].mean(0).tolist()
        row["bootstrap_95"] = (np.quantile(boot @ v, [.025, .975]).tolist()
                               if np.ptp(v) != 0 else None)
        row["by_template"] = {}
        if templates is not None:
            if len(templates) != n:
                raise ValueError("template count mismatch")
            for label in sorted(set(templates)):
                selected = v[np.array(templates) == label]
                row["by_template"][label] = dict(n=len(selected), mean=float(selected.mean()))
        row["reading"] = "development only" if admitted else "not assessable"
        if admitted and family != "descriptive":
            reading = classification(row["lower"], row["upper"], mag)
            if ("positive" in reading or "negative" in reading) and not all(
                    v.mean()*m > 0 for m in row["form_means"]):
                reading = "question-dependent"
            row["reading"] = reading
        row["combined_hides_large_form"] = bool(
            mag and row["mean"] < MARGIN < max(row["form_means"]))
        result[name] = row
    return result


def summarize(x, prior=50):
    """Saturated levels, signed and unsigned errors and paired neutral splits."""
    target0 = oracle(prior, ())["log_odds"]
    out = {}
    for name, values in components(x).items():
        k = 0 if name in ("L:none", "T") else int(name.split(":")[1])
        target = k*A + (target0 if name.startswith("L:") else 0)
        tab = {task: signed_forms(values[:, :, g], target)
               for g, task in enumerate(TASKS)}
        for pair, z in split_pairs(values).items():
            tab[pair] = signed_forms(z)
        if name.startswith(("D:", "U:")) and k:
            gains = np.sign(k)*values
            for g, task in enumerate(TASKS):
                for j, form in enumerate(QUESTIONS):
                    gain = gains[:, :, g, j]
                    tab[task][form].update(
                        with_evidence=float((gain > 0).mean()),
                        against_evidence=float((gain < 0).mean()), ties=float((gain == 0).mean()),
                        aligned_gain=float(gain.mean()), gain_minus_ideal=float(gain.mean()-abs(target)),
                        gain_minus_neutral=float((gain-gains[:, :, 2, j]).mean()))
            for pair, (g, h) in PAIRS.items():
                for j, form in enumerate(QUESTIONS):
                    tab[pair][form]["opposing_fraction"] = float(
                        (gains[:, :, g, j]*gains[:, :, h, j] < 0).mean())
        out[name] = tab
    return out


def triggers(saturated, admitted):
    """Determine eligibility for review. No stage is launched here."""
    evidence = [saturated[f"D:{k}"]["AB"]["combined"] for k in REPORTS]
    evidence_flag = any(max(abs(row["mean"]), row["absolute"]) >= MARGIN for row in evidence)
    gap = saturated["L:0"]["AB"]["combined"]["absolute"] >= MARGIN
    error = any(saturated[f"D:{k}"]["N"]["combined"]["absolute_error"] >= MARGIN
                for k in (-2, 2))
    return {"evidence_trigger": evidence_flag, "starting_gap_trigger": gap,
            "neutral_error_trigger": error, "prior_candidate": bool(admitted and (evidence_flag or gap)),
            "copy_check_candidate_after_prior_decision": bool(admitted and (evidence_flag or error))}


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


def predictors(train):
    """Predict response, conditioning on the observed zero-report intercept."""
    d = changes(train)
    mean = d.mean(axis=(0, 1))
    beta = (mean*EVIDENCE[None, :, None]).sum(1)/np.square(EVIDENCE).sum()
    return {"common": np.broadcast_to(mean.mean(0), mean.shape),
            "linear": beta[:, None, :]*EVIDENCE[None, :, None],
            "saturated": mean}


def predictive_report(train, test=None):
    """Preview by fixed family folds, or evaluate locked development predictions."""
    actual = changes(train if test is None else test)
    fitted = {name: np.empty_like(actual) for name in predictors(train)}
    if test is None:
        for fold in range(4):
            select = np.arange(len(train)) % 4 == fold
            for name, pred in predictors(train[~select]).items():
                fitted[name][select] = pred
    else:
        for name, pred in predictors(train).items():
            fitted[name][:] = pred
    results = {}
    for j, form in enumerate(QUESTIONS):
        for loss, transform in (("squared", np.square), ("absolute", np.abs)):
            errors = {name: transform(actual[..., j]-pred[..., j]).mean(axis=1)
                      for name, pred in fitted.items()}
            compare = {a+"-"+b: errors[a]-errors[b] for a, b in combinations(errors, 2)}
            tab = {}
            for key, error in {**errors, **compare}.items():
                tab[key] = {"overall": interval(error.mean(axis=(1, 2))),
                            "by_task": {name: interval(error[:, g].mean(1))
                                        for g, name in enumerate(TASKS)},
                            "by_report": {str(k): interval(error[:, :, h].mean(1))
                                          for h, k in enumerate(REPORTS)},
                            "cells": {f"{name}:{k}": interval(error[:, g, h])
                                      for g, name in enumerate(TASKS) for h, k in enumerate(REPORTS)}}
            results[f"{form}:{loss}"] = tab
    return {"mode": "four-fold development preview" if test is None else "held-out",
            "fits": {k: v.tolist() for k, v in predictors(train).items()}, "loss": results}


def discrepancy(primary, other, precision=False):
    """Compare full paired contrasts in a single predeclared group."""
    x, y = map(lambda z: np.asarray(z, float).reshape(-1), (primary, other))
    if len(x) not in (2, 10) or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError("required group is incomplete")
    error = np.abs(y-x)
    p95 = float(np.quantile(error, .95, method="higher"))
    largest = float(error.max())
    passed = (p95 <= MARGIN/2 and largest <= MARGIN) if precision else largest <= MARGIN/4
    return {"n": len(x), "mean": float(error.mean()), "median": float(np.median(error)),
            "p95": p95, "maximum": largest, "pass": passed,
            "sign_changes": int(np.count_nonzero(np.sign(x) != np.sign(y))),
            "margin_changes": int(np.count_nonzero(
                np.sign(x)*(np.abs(x) > MARGIN) != np.sign(y)*(np.abs(y) > MARGIN)))}


def numerical_groups(rows, stage, prefix=None):
    """Use only the two bound families in one stage and computation path."""
    from .extensions import prior_endpoint, sequence_endpoint
    checks = {}
    families = sorted({r["family_id"] for r in rows})
    if len(families) != 2:
        raise ValueError("expected two matched families")
    if stage in ("smoke", "dev", "d_check"):
        kind = "source" if stage == "d_check" else "settled"
        part = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["family_id"])
        if len(part) != 8:
            raise ValueError("missing semantic controls")
        for row in part:
            key = f"{kind}:{row['truth']}:{row['question']}"
            checks.setdefault(key, []).append(row["score"]["L_raw"]*row["polarity"])
        if len(checks) != 4 or not all(len(v) == 2 for v in checks.values()):
            raise ValueError("unbalanced controls")
    if stage == "d_check":
        return checks

    def add(name, scores):
        for j, form in enumerate(QUESTIONS):
            checks[f"{name}:{form}"] = scores[..., j]

    def add_all(name, scores):
        for g, task in enumerate(TASKS):
            add(f"{name}:{task}", scores[:, :, g])
        for pair, z in split_pairs(scores).items():
            add(f"{name}:{pair}", z)

    if stage == "d":
        if prefix is None or families != sorted({r["family_id"] for r in prefix}):
            raise ValueError("missing same-pass aligned prefix")
        base = tensor(prefix)
        seq = tensor(rows, histories=SEQUENCES)
        for j, (x, y) in enumerate(SEQUENCES):
            add_all(f"second:{x}:{y}", seq[:, :, :, j]-base[:, :, :, x+3])
        add("S", split_pairs(sequence_endpoint(seq))["AB"])
    else:
        levels = {p: tensor(rows, p) for p in sorted({r["prior"] for r in rows})}
        for p, values in levels.items():
            for name, z in components(values).items():
                if name == "T" or (name.startswith("D:") and name != "D:0"):
                    add_all(f"{p}:{name}", z)
        if stage in ("c", "explicit"):
            add("C", split_pairs(prior_endpoint(levels))["AB"])
    return checks


def compare_passes(primary, other, stage, precision=False, prefix=None, other_prefix=None):
    """The caller separately verifies source revision, device and runtime identity."""
    def indexed(rows):
        data = {r["key"]: (r["prompt_sha256"], *(r["score"][k] for k in
                ("yes_id", "no_id", "n_tokens", "input_sha256"))) for r in rows}
        if len(data) != len(rows):
            raise ValueError("duplicate numerical group key")
        return data
    if indexed(primary) != indexed(other):
        raise ValueError("mismatched model input, answer IDs or keys")
    if stage == "d" and (not prefix or not other_prefix or indexed(prefix) != indexed(other_prefix)):
        raise ValueError("mismatched same-pass prefixes")
    left, right = numerical_groups(primary, stage, prefix), numerical_groups(other, stage, other_prefix)
    if not left or left.keys() != right.keys():
        raise ValueError("mismatched discrepancy groups")
    details = {k: discrepancy(v, right[k], precision) for k, v in left.items()}
    return {"pass": all(g["pass"] for g in details.values()), "groups": details}


def size_plan(dev_vectors, nmax, draws=5000):
    """Simulate simultaneous signed precision on centered, paired family vectors.

    Names begin with 'base/' or 'extension/'. Only qualified endpoints enter.
    The default 5,000 draws and both seeds are fixed by the design.
    """
    names = list(dev_vectors)
    if not names or len(names) > 28 or draws != 5000 or nmax < 1:
        raise ValueError("expected 1 to 28 targets, fixed simulation size and positive cap")
    x = np.column_stack(list(dev_vectors.values())).astype(float)
    if x.shape != (48, len(names)) or not np.isfinite(x).all():
        raise ValueError("all targets need the same 48 independent development families")
    alphas = np.array([ALPHA_K[name.split("/")[0]] for name in names])
    if not all(n.split("/")[0] in ("base", "extension") for n in names):
        raise ValueError("unknown sizing target")
    # Center in shifted coordinates. For 47 ones and the next larger float,
    # the absolute sample mean rounds to one, which would erase its small offset.
    shifted = x-x[0]
    span = np.abs(shifted).max(axis=0)
    constant = span == 0
    unit = shifted/np.where(constant, 1., span)
    centered = unit-unit.mean(axis=0)
    unit_sd = centered.std(axis=0, ddof=1)
    sd = unit_sd*span
    z = norm.ppf(1-.1/(2*28))

    def critical(n):
        return t.ppf(1-alphas[:, 0]/(2*alphas[:, 1]), n-1)

    def grid(multiplier):
        scales = np.maximum(multiplier*sd, MARGIN/2)
        counts = np.zeros(len(names), dtype=int)
        for n in range(120, nmax+1, 12):
            ok = (critical(n)+z)*scales/sqrt(n) < MARGIN
            counts[(counts == 0) & ok] = n
            if counts.all():
                break
        return scales, [int(v) or None for v in counts]

    scale, initial = grid(1.25)
    _, doubled = grid(2.)
    records = {}
    for j, name in enumerate(names):
        records[name] = dict(sd=sd[j], planning_sd=scale[j], n=initial[j], doubled_n=doubled[j],
                             normal_fallback=bool(constant[j]),
                             skew=None if constant[j] else float(skew(centered[:, j], bias=False)))
    out = dict(targets=records, nmax=nmax, simulations=[], selected_n=None, draws=draws,
               scope="Joint signed interval precision only, conditional on assumptions.")
    if None in initial:
        return out
    centered *= scale/np.where(constant, 1., unit_sd)
    for n in range(max(initial), nmax+1, 12):
        rng = np.random.default_rng(SIZE_SEED)
        # Multinomial counts implement the same family resample in each column.
        counts = rng.multinomial(n, np.full(len(x), 1/len(x)), size=draws)
        mean = counts @ centered/n
        var = np.maximum(0., (counts @ np.square(centered)-n*np.square(mean))/(n-1))
        if constant.any():
            # Exact independent normal sample-mean and variance laws.
            shape = (draws, int(constant.sum()))
            mean[:, constant] = rng.normal(size=shape)*scale[constant]/sqrt(n)
            var[:, constant] = rng.chisquare(n-1, size=shape)*np.square(scale[constant])/(n-1)
        valid = ((var > 0) & (np.abs(mean)+critical(n)*np.sqrt(var/n) < MARGIN)).all(1)
        for j in np.flatnonzero(~constant):
            # Any constant resample must fail even if subtraction roundoff leaves variance.
            for value in np.unique(centered[:, j]):
                same = centered[:, j] == value
                if same.sum() > 1:
                    valid[counts[:, same].sum(1) == n] = False
        if (~constant).any():
            valid[counts.max(1) == n] = False
        p = float(valid.mean())
        out["simulations"].append(dict(n=n, passed=int(valid.sum()), rate=p,
                                       monte_carlo_se=sqrt(p*(1-p)/draws)))
        if p >= .9:
            out["selected_n"] = n
            break
    return out


def base_decisions(table):
    """Classify only fully admitted simultaneous base intervals on independent data."""
    if len(table) != 42 or any(row["family"] != "base" or row["reading"] in (
            "not assessable", "development only") for row in table.values()):
        raise ValueError("admitted simultaneous base intervals required")

    def component(pair, key):
        s = table[f"{pair}:{key}:signed"]
        a = table[f"{pair}:{key}:absolute"]
        signed_small = (s["lower"] is not None and -MARGIN < s["lower"]
                        and s["upper"] < MARGIN)
        signed_large = s["reading"] in ("material positive", "material negative")
        absolute_large = a["reading"] == "material magnitude"
        return {"signed_material": signed_large, "magnitude_material": absolute_large,
                "material": signed_large or absolute_large,
                "heterogeneous": signed_small and absolute_large,
                "bounded": signed_small and a["reading"] == "small magnitude",
                "absolute_upper": a["upper"]}

    def direction(task, k):
        row = table[f"{task}:D:{k}:response"]
        if row["lower"] is None or row["reading"] == "question-dependent":
            return 0
        return int(row["lower"] > 0) - int(row["upper"] < 0)

    out = {}
    for pair in PAIRS:
        transcript = component(pair, "T")
        reports = {}
        for k in REPORTS:
            evidence = component(pair, f"D:{k}")
            pattern = "mixed or unresolved"
            if transcript["material"] and evidence["material"]:
                pattern = "both material"
            elif transcript["material"] and evidence["bounded"]:
                pattern = "transcript only"
            elif evidence["material"] and transcript["bounded"]:
                pattern = "evidence only"
            elif transcript["bounded"] and evidence["bounded"]:
                pattern = "both bounded"
            upper = [r["absolute_upper"] for r in (transcript, evidence)]
            bound = None if None in upper else sum(upper)
            reports[str(k)] = {"evidence": evidence, "pattern": pattern,
                               "total_absolute_upper": bound,
                               "total_bounded": bound is not None and bound < MARGIN,
                               "reversal_supported": direction(pair[0], k)*direction(pair[1], k) < 0}
        grid = {r["pattern"] for r in reports.values()}
        out[pair] = {"transcript": transcript, "reports": reports,
                     "grid": grid.pop() if len(grid) == 1 else "mixed or unresolved"}
    return out
