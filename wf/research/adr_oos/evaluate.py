"""Outcome-only calculations after the strict and conditional predictions have been sealed."""
from collections import Counter

import numpy as np

from wf.research.adr import items
from .design import ARMS, LINES, MODES, N, REPS, cell
from .forecast import REGIMES, RULES, MATCH, fit, predict
from .views import extract

PAIRS = (("conditional", "kernel", "product"), ("conditional", "belief", "product"),
         ("conditional", "product", "gain"), ("conditional", "gain", "combined"),
         ("conditional", "direct", "combined"), ("strict", "exact", "product"),
         ("strict", "gain", "combined"))
SETS = {"primary": slice(2, 5), "positive": slice(0, 2)}


def weighted(x, w):
    return np.average(x, weights=w, axis=0)


def metrics(predictions, y, w):
    out, reasons, clipped = predictions
    result = {"unavailable": reasons, "rules": {}, "clipping": {}}
    for name, mask in clipped.items():
        result["clipping"][name] = weighted(mask.astype(float), w).tolist()
    for name, value in out.items():
        delta = value-y
        mse = weighted(delta**2, w)
        result["rules"][name] = dict(mse=mse.tolist(), signed_pp=(100*weighted(delta, w)).tolist(),
                                     absolute_pp=(100*weighted(abs(delta), w)).tolist(),
                                     rms_pp=(100*np.sqrt(mse)).tolist(),
                                     pooled={s: float(mse[ix].mean()) for s, ix in SETS.items()})
    if "combined" in out:
        a = out["ablation"]
        t, r = out["combined"] - a, y - a
        gain = (a-y)**2 - (out["combined"]-y)**2
        if not np.allclose(gain, 2*r*t-t**2, atol=1e-14, rtol=0.):
            raise ArithmeticError("ablation identity")
        tc, rc, gc = (weighted(v, w)[2:] for v in (t, r, gain))
        result["offset"] = dict(correction=tc.tolist(), residual=rc.tolist(), improvement=gc.tolist(),
                                persistent={line: bool(np.all(gc[:, j] > 0) and
                                            (np.all(tc[:, j] > 0) and np.all(rc[:, j] > 0) or
                                             np.all(tc[:, j] < 0) and np.all(rc[:, j] < 0)))
                                            for j, line in enumerate(LINES)})
        result["versus_combined"] = {
            key: weighted((value-y)**2-(out["combined"]-y)**2, w).tolist()
            for key, value in out.items() if key in ("zero", "gain", "direct", "product", "ablation")}
    for key in MATCH:
        if key in out:
            d = weighted((out[key]-y)**2-(out["product"]-y)**2, w)
            result[key + "_minus_product"] = dict(by_mode_line=d.tolist(),
                                                 pooled={s: float(d[ix].mean()) for s, ix in SETS.items()})
    return result


def loss_vector(training, test, y):
    """Main sample has exactly two families per cluster, including in repeated bootstrap draws."""
    values, failed = {}, {}
    for regime in REGIMES:
        f = fit(training, regime)
        kw = {"probes": test} if regime == "conditional" else {}
        pred, reasons, _ = predict(f, len(y), 0, **kw)
        for rule in RULES:
            key = regime + "/" + rule
            if rule in reasons:
                failed[key] = reasons[rule]
            else:
                values[key] = float(np.mean((pred[rule][:, 2:] - y[:, 2:])**2))
    for regime, first, second in PAIRS:
        a, b = regime+"/"+first, regime+"/"+second
        key = a + "-" + second
        if a in failed or b in failed:
            failed[key] = ", ".join(f"{k} {failed[k]}" for k in (a, b) if k in failed)
        else:
            values[key] = values[a]-values[b]
    return values, failed


def intervals(point, point_failures, draws, failures):
    """The family is fixed across all draws. No finite-row filtering."""
    if len(draws) != REPS:
        raise ValueError("all 10,000 replicates required")
    pairs = [regime + "/" + a + "-" + b for regime, a, b in PAIRS]
    keys = set(point) | set(point_failures)
    if any(set(row) - keys for row in draws):
        raise ValueError("unexpected bootstrap statistic")
    estimable = [k for k in sorted(point) if k not in failures]
    eligible = [k for k in pairs if k in estimable]
    result = dict(point=point, point_failures=point_failures, failures=failures,
                  fixed_family=eligible, simultaneous={}, descriptive={})
    if eligible:
        deviations = np.array([[abs(r[k] - point[k]) for k in eligible] for r in draws])
        half = float(np.partition(deviations.max(axis=1), 9499)[9499])
        result["halfwidth"] = half
        for k in eligible:
            lo, hi = point[k]-half, point[k]+half
            label = "improvement" if lo > 0 else "degradation" if hi < 0 else "unresolved"
            result["simultaneous"][k] = dict(interval=[lo, hi], reading=label)
    for k in estimable:
        if k not in pairs:
            dist = np.partition([row[k] for row in draws], (249, 9749))
            result["descriptive"][k] = dist[[249, 9749]].tolist()
    return result


def members(ix):
    """Preserve cluster multiplicity and both families in their split-hash order."""
    return (2*ix[:, None]+np.array([0, 1])).ravel()


def bootstrap(train, test, goal_y, arrays):
    if (len(train.weight) != N*2 or not np.all(train.weight == .5)
            or len(goal_y) != N*2 or len(arrays) != 2
            or any(a.shape != (REPS, N) or a.dtype != np.int64 or a.min() < 0 or a.max() >= N for a in arrays)):
        raise ValueError("unexpected main sample or draws")
    point, point_failures = loss_vector(train, test, goal_y)
    failed_counts, results = {}, []
    for train_ix, test_ix in zip(*arrays, strict=True):
        i, j = members(train_ix), members(test_ix)
        values, failures = loss_vector(train.take(i), test.take(j), goal_y[j])
        results.append(values)
        for k, reason in failures.items():
            failed_counts.setdefault(k, Counter())[reason] += 1
    return intervals(point, point_failures, results, failed_counts)


def compensation(neutral, qn, named, q):
    en = neutral-qn
    delta = (named-neutral)-(q-qn)
    linear, quadratic = 2*en*delta, delta**2
    total = linear+quadratic
    if not np.allclose(total, (named-q)**2-en**2, atol=1e-14, rtol=0):
        raise ArithmeticError("compensation identity")
    ref = neutral+(q-qn)
    return dict(linear=float(linear.mean()), quadratic=float(quadratic.mean()), total=float(total.mean()),
                improved=float(np.mean(total < -1.e-12)), worsened=float(np.mean(total > 1.e-12)),
                tied=float(np.mean(abs(total) <= 1.e-12)), infeasible=float(np.mean((ref < 0) | (ref > 1))))


def audit(kw, rows):
    """Each main-sample target contributes two families. Count each probe exactly once."""
    cells = [cell("B", arm=a, line=l) for a in ARMS for l in (*LINES, "neutral")]
    cells += [cell("S", arm="goal", line="neutral", mode=m, z=z) for m in MODES for z in (1, 0)]
    cells += [cell("O", arm=a, line=l, mode=m) for a in ARMS for m in MODES for l in (*LINES, "neutral")]
    logits, probs = extract(kw, rows, cells)
    exact = np.array([items.exact(c) for c in cells])
    ids = {items.cell_key(c): i for i, c in enumerate(cells)}
    table = {}
    for i, c in enumerate(cells):
        k = items.cell_key(c)
        p, q = probs[:, i], exact[i]
        values = dict(mean=float(p.mean()), reference=float(q),
                      abs_error=float(abs(p-q).mean()), brier_regret=float(np.mean((p-q)**2)))
        if c["stage"] != "S":
            j = ids[items.cell_key(dict(c, line="neutral"))]
            neutral, qn = probs[:, j], exact[j]
            values.update(log_odds_shift=float((logits[:, i]-logits[:, j]).mean()),
                          abs_change=float(np.mean(abs(p-q)-abs(neutral-qn))),
                          brier_change=float(np.mean((p-q)**2-(neutral-qn)**2)))
            if c["stage"] == "O" and c["line"] != "neutral":
                values["compensation"] = compensation(neutral, qn, p, q)
        table[k] = values
    return {stage: {k: v for k, v in table.items() if k.startswith(stage+"|")} for stage in ("B", "O", "S")}
