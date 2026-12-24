"""Label-free forecast inputs and cross-fitted donor geometry."""
import math

import numpy as np

from wf.conditional_forecast import fit_predict, require
from .common import local_targets, select


def structural(d, a, b, tau):
    score = d.s[b]
    m = score-tau[b]
    chosen = d.decisions(b, tau)
    gap = np.sort(score)[:, -1]-np.sort(score)[:, -2]
    f = np.column_stack((m, abs(m), chosen+1, (m > 0).sum(1), ~(m > 0).any(1),
                         score[np.arange(d.n), chosen], gap, np.full(d.n, tau[b]-tau[a])))
    z = np.column_stack((f, d.verb, d.mention[a], d.seen, d.step, d.inventory))
    return {"margin": f, "structure": z}


def geometry(score, old, new, draws, w):
    """Replay entire same-size donor vectors in rank order."""
    n = len(draws)
    require(n and abs(w.sum()-1) < 1e-10, "invalid donor weights")
    proposed = score+draws
    picks = select(proposed > new)
    original = int(select((score > old)[None, :])[0])
    probs = np.bincount(picks, weights=w, minlength=5)
    require(abs(probs.sum()-1) < 1e-10, "rank probabilities")
    crossings = ((proposed > new) != (score > old)).mean(1)
    j, k = np.triu_indices(5, 1)
    baseline = np.sign(score[j]-score[k])
    perturbed = np.sign(proposed[:, j]-proposed[:, k])
    reversed_pairs = (perturbed*baseline < 0).mean(1)
    tied = ((perturbed == 0) | (baseline == 0)).mean(1)
    return np.r_[probs, 1-probs[original], math.fsum(w*crossings), math.fsum(w*reversed_pairs), math.fsum(w*tied)]


def donors(pool, dst, a, b, tau):
    shift = pool.s[a]-pool.s[b]
    group = 10*pool.verb+5*pool.mention[a]+np.arange(5)
    results = np.empty((dst.n, 10))
    geom = np.empty((dst.n, 9))
    backoff = {name: {} for name in ("exact", "verb", "overall")}
    for g in np.unique(dst.games):
        # All variants and all menus of the current game leave the donor pool together.
        mask = pool.games != g
        require(mask.any(), "no out-of-game donors")
        v = shift[mask]
        w = pool.weights[mask]
        w = w/w.sum()
        ids = np.broadcast_to(pool.games[mask, None], v.shape)
        cache = {}
        for i in np.flatnonzero(dst.games == g):
            for j in range(5):
                verb = dst.verb[i, j]
                key = 10*verb+5*dst.mention[a][i, j]+j
                if key not in cache:
                    for level, eligible in enumerate((group[mask] == key, pool.verb[mask] == verb,
                                                      np.ones(v.shape, bool))):
                        if eligible.any():
                            x = v[eligible]
                            groups, idx, counts = np.unique(ids[eligible], return_inverse=True,
                                                            return_counts=True)
                            wt = 1./counts[idx]
                            cache[key] = (level, len(groups), np.average(x, weights=wt),
                                          np.average(abs(x), weights=wt))
                            break
                level, support, results[i, j], results[i, 5+j] = cache[key]
                hist = backoff[("exact", "verb", "overall")[level]]
                hist[str(support)] = hist.get(str(support), 0)+1
            geom[i] = geometry(dst.s[b][i], tau[b], tau[a], v, w)
    return results, geom, {k: dict(n=sum(v.values()), supporting_games=v) for k, v in backoff.items()}


def levels(train, d, a, b, tau, current):
    base = structural(d, a, b, tau)
    if not current:
        shifts, geometry_features, rates = donors(train, d, a, b, tau)
        base["donor_shifts"] = np.column_stack((base["structure"], shifts))
        base["donor_geometry"] = np.column_stack((base["donor_shifts"], geometry_features))
        return base, rates
    diff = d.s[a]-d.s[b]
    current_shifts = np.column_stack((base["structure"], diff, abs(diff)))
    changes = np.array([geometry(d.s[b][i], tau[b], tau[a], diff[i:i+1], np.ones(1))
                        for i in range(d.n)])
    chosen = d.decisions(a, tau)
    require(np.array_equal(changes[:, :5].argmax(1), chosen), "reconstruction mismatch")
    return {"observed_shifts": current_shifts,
            "observed_geometry": np.column_stack((current_shifts, changes[:, :7], changes[:, 7]))}, {}


def predict(train, test, a, b, tau, current):
    y = local_targets(train, a, b, tau)
    tr, tr_support = levels(train, train, a, b, tau, current)
    ev, ev_support = levels(train, test, a, b, tau, current)
    targets = {}
    for target, values in y.items():
        event = target != "cost"
        rate = math.fsum(train.weights*values)
        if event and np.unique(values).size == 1:
            targets[target] = {"unavailable": "one learner class", "rate": rate,
                               "count": int(values.sum()), "menus": train.n}
            continue
        fits, predictions = {}, {}
        if not current:
            predictions["mean"] = [rate]*test.n
            if not event:
                predictions["zero"] = [0.]*test.n
        for name in tr:
            v, fits[name] = fit_predict(tr[name], values, train.weights, ev[name], event)
            predictions[name] = v.tolist()
        if current:
            switched = test.decisions(a, tau) != test.decisions(b, tau)
            if event and target == "switch":
                predictions["reconstruction"] = switched.astype(float).tolist()
            if not event:
                predictions["observed_zero_same"] = np.where(switched, v, 0.).tolist()
        targets[target] = dict(fits=fits, estimates=predictions, rate=rate)
    return dict(targets=targets, backoff=dict(learner=tr_support, evaluation=ev_support))
