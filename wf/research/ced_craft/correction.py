"""Calibration, mixture learning, frozen transfer and disagreement detectors."""
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, xlogy

from wf.conditional_forecast import fit_predict, require, PENALTY
from .common import ARMS, select, threshold


def cal_maps(cal):
    maps, blocked = {}, {}
    for line in ARMS:
        scores = cal.s[line].reshape(-1, 1)
        if np.unique(cal.y).size != 2 or np.ptp(scores) == 0:
            blocked[line] = "single class or constant calibration score"
            continue
        _, fitted = fit_predict(scores, cal.y.ravel().astype(float), np.repeat(cal.weights/5, 5), scores, True)
        if not fitted["keep"][0] or fitted["coefficients"][-1] <= 0:
            blocked[line] = "nonpositive Platt slope"
        else:
            maps[line] = fitted
    return maps, blocked


def platt(fit, scores):
    b, a = fit["coefficients"]
    return b+a*(scores-fit["center"][0])/fit["scale"][0]


def within(scores, y):
    wins = scores[:, :, None]-scores[:, None, :]
    pairs = y[:, :, None] & ~y[:, None, :]
    counts = pairs.sum((1, 2))
    return (((wins > 0)+.5*(wins == 0))*pairs).sum((1, 2))/np.maximum(counts, 1), counts > 0


def average_rank(data, values):
    auc, valid = within(values, data.y)
    means = [auc[(data.games == g) & valid].mean() for g in np.unique(data.games[valid])]
    require(means, "no mixed learner menus")
    return float(np.mean(means))


def evidence(d, line, ablated=False):
    features = [d.seen, abs(d.s["blind"]), np.broadcast_to(d.step[:, None], (d.n, 5))]
    if not ablated:
        features = [d.mention[line], *features[:2], abs(d.s[line]-d.s["blind"]), features[-1]]
    return np.column_stack([x.ravel() for x in features])


def fit_weight(x, d, lb, la):
    w, y = np.repeat(d.weights/5, 5), d.y.ravel()
    center = np.einsum("i,ij->j", w, x)
    scale = np.sqrt(np.einsum("i,ij->j", w, (x-center)**2))
    keep = (np.ptp(x, axis=0) > 0) & (scale > 0)
    z = np.column_stack((np.ones(x.shape[0]), ((x-center)[:, keep]/scale[keep])))
    b, a = [log_expit(np.where(y, t.ravel(), -t.ravel())) for t in (lb, la)]

    def fun(theta):
        f = np.einsum("ij,j->i", z, theta)
        choice_a, choice_b = log_expit(f)+a, log_expit(-f)+b
        lp = np.logaddexp(choice_a, choice_b)
        value = -math.fsum(w*lp)+PENALTY*math.fsum(theta[1:]**2)
        grad = np.einsum("ij,i->j", z, w*(expit(f)-np.exp(choice_a-lp)))
        grad[1:] += 2*PENALTY*theta[1:]
        return value, grad

    report = dict(center=center.tolist(), scale=scale.tolist(), keep=keep.tolist(), starts=[])
    fits = []
    for start in (-2., 0., 2.):
        init = np.zeros(z.shape[1])
        init[0] = start
        opt = minimize(fun, init, jac=True, method="L-BFGS-B",
                       bounds=[(-12., 12.)]+[(None, None)]*(len(init)-1),
                       options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-9})
        finite = bool(np.isfinite(opt.x).all() and np.isfinite(opt.fun) and np.isfinite(opt.jac).all())
        pg = opt.jac.copy()
        pg[0] = opt.x[0]-np.clip(opt.x[0]-pg[0], -12., 12.)
        size = float(np.max(abs(pg))) if finite else None
        ok = bool(finite and opt.success and size < 1e-6)
        report["starts"].append(dict(start=start, success=ok, gradient=size,
                                     objective=float(opt.fun) if finite else None,
                                     boundary=bool(finite and abs(opt.x[0]) >= 12-1e-9)))
        fits.append(opt)
    if not all(r["success"] for r in report["starts"]):
        report["unavailable"] = "at least one mixture start failed convergence"
        return report
    best = min(o.fun for o in fits)
    index = next(i for i, o in enumerate(fits) if o.fun <= best+1e-12)
    report.update(coefficients=fits[index].x.tolist(), selected=index)
    return report


def alpha(fit, x):
    b = np.asarray(fit["coefficients"])
    keep = np.asarray(fit["keep"])
    z = (x-np.asarray(fit["center"]))[:, keep]/np.asarray(fit["scale"])[keep]
    return expit(b[0]+np.einsum("ij,j->i", z, b[1:])).reshape(-1, 5)


def mixer(cal, train, maps):
    lb = platt(maps["blind"], train.s["blind"])
    la = platt(maps["aware"], train.s["aware"])
    b, a = expit(lb), expit(la)
    mix = {m: fit_weight(evidence(train, "aware", m == "ablation"), train, lb, la)
           for m in ("learned", "ablation")}
    if not np.any(train.y.any(axis=1) & (~train.y).any(axis=1)):
        mix["unavailable"] = "no mixed learner menus for grid selection"
        return mix
    grid = np.arange(11)/10
    rank = [average_rank(train, (1-v)*b+v*a) for v in grid]
    qs = [.5, .75, .9, .95]
    cuts = np.quantile(abs(cal.s["aware"]-cal.s["blind"]), qs, method="linear")
    jump = abs(train.s["aware"]-train.s["blind"])
    gate_scores = [average_rank(train, np.where(jump > t, b, a)) for t in cuts]
    mix.update(fixed_weight=float(grid[np.argmax(rank)]), fixed_grid_auc=rank,
               gate_percentile=qs[int(np.argmax(gate_scores))], gate_cutoff=float(cuts[np.argmax(gate_scores)]),
               gate_grid_auc=gate_scores)
    return mix


def proposals(d, maps, mix, line):
    scores, alphas = {}, {}
    if "blind" in maps:
        scores["platt_omitted"] = expit(platt(maps["blind"], d.s["blind"]))
    if "aware" in maps:
        scores["platt_context"] = expit(platt(maps["aware"], d.s[line]))
    if len(scores) != 2:
        return scores, alphas
    b, a = scores["platt_omitted"], scores["platt_context"]
    if "fixed_weight" in mix:
        t = mix["fixed_weight"]
        scores["fixed"] = (1-t)*b+t*a
        scores["gate"] = np.where(abs(d.s[line]-d.s["blind"]) > mix["gate_cutoff"], b, a)
    for name in ("learned", "ablation"):
        if "unavailable" in mix[name]:
            continue
        w = alphas[name] = alpha(mix[name], evidence(d, line, name == "ablation"))
        scores[name] = (1-w)*b+w*a
    return scores, alphas


def apply(test, line, maps, mix, cutoff, tau):
    scores, alphas = proposals(test, maps, mix, line)
    decisions = {k: x > cutoff[k] for k, x in scores.items()}
    omitted = test.s["blind"] > tau["blind"]
    context = test.s[line] > tau["aware"]
    decisions.update(omitted=omitted, context=context, union=omitted | context,
                     neutral=test.s["neutral"] > tau["neutral"])
    raw = dict(omitted=test.s["blind"], context=test.s[line], neutral=test.s["neutral"])
    if line == "swapped":
        decisions["native_swapped"] = test.s[line] > tau[line]
        raw["native_swapped"] = test.s[line]
    for ref in ("context", "omitted"):
        if "platt_"+ref in scores:
            require(np.array_equal(decisions[ref], decisions["platt_"+ref]) and
                    np.array_equal(np.sign(np.diff(np.sort(raw[ref]), axis=1)),
                                   np.sign(np.diff(np.sort(scores["platt_"+ref]), axis=1))),
                    "numerical Platt ties require review")
    return {k: dict(accepted=v.tolist(), picks=select(v).tolist(),
                    scores=(raw[k] if k in raw else scores[k]).tolist() if k != "union" else None,
                    probability=k in scores, alpha=alphas[k].tolist() if k in alphas else None)
            for k, v in decisions.items()}


def detector(train, test, tau, maps):
    errors = ((train.s["aware"] > tau["aware"]) != train.y).ravel().astype(float)
    if np.unique(errors).size < 2 or not {"blind", "aware"} <= maps.keys():
        return dict(unavailable="single learner class or unavailable calibration",
                    positive=int(errors.sum()), n=len(errors))

    def design(d):
        columns = []
        for line in ("blind", "aware"):
            x = d.s[line]
            m = x-tau[line]
            p = expit(platt(maps[line], x))
            columns.extend([x, m, abs(m), -xlogy(p, p)-xlogy(1-p, 1-p)])
        columns.extend([d.verb, d.mention["aware"], d.seen, np.arange(1, 6),
                        d.step[:, None], d.inventory[:, None]])
        base = np.column_stack([np.broadcast_to(x, (d.n, 5)).ravel() for x in columns])
        delta = abs(d.s["aware"]-d.s["blind"])
        return base, np.column_stack((base, delta.ravel(), (delta*d.mention["aware"]).ravel()))

    fits = {}
    for name, x, z in zip(("two_scores", "disagreement"), design(train), design(test), strict=True):
        p, fit = fit_predict(x, errors, np.repeat(train.weights/5, 5), z, True)
        fits[name] = dict(predictions=p.reshape(-1, 5).tolist(), fit=fit)
    return fits


def correction(cal, train, test, tau):
    maps, unavailable = cal_maps(cal)
    mix = (mixer(cal, train, maps) if {"blind", "aware"} <= maps.keys()
           else {"unavailable": "missing component map"})
    calibration, _ = proposals(cal, maps, mix, "aware")
    cutoff = {k: threshold(s, cal.y) for k, s in calibration.items()}
    return dict(calibration=maps, blocked_maps=unavailable, mixture=mix, thresholds=cutoff,
                methods={line: apply(test, line, maps, mix, cutoff, tau) for line in ("aware", "swapped")},
                detector=detector(train, test, tau, maps))
