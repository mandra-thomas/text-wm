"""Development fitting and prospective lock. No evaluation target or outcome path."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from wf.conditional_forecast import digest, publish, require
from wf.research.ced_craft.common import (
    Data, MODELS, TASK, read_pin, select, validate, weights,
)
from wf.research.ced_craft.forecast import structural
from wf.research.ds_pa.dep_env import EnvState, EpisodeSpec, Recipe
from wf.conditional_forecast import fit_predict

HERE = Path(__file__).resolve().parent
PAIRS = (("aware", "blind"), ("aware", "neutral"), ("swapped", "blind"), ("swapped", "neutral"))
ARMS = ("independent", "covariance", "equicorrelation", "empirical", "empirical_independent", "donor")
BASE = ("mean", "margin", "visible", "structure")
RIVALS = (*BASE, "equicorrelation", "empirical", "empirical_independent", "donor")
FOLDS = 4
SEEDS = (2026122411, 2026122412)
N = 5
MARGIN_WIDTH = 2*N+6


def folds(games):
    """Map every menu from the same game to the same held-out fold."""
    order = sorted(set(games), key=lambda g: digest(f"fallback-v1|{g}".encode()))
    lookup = {game: i % FOLDS for i, game in enumerate(order)}
    return np.array([lookup[game] for game in games])


def cutoff(scores, works, percent=10):
    negatives = np.sort(scores[~works])
    require(len(negatives) > 0, "no calibration failures")
    k = len(negatives) * percent // 100
    return float(negatives[-k - 1] if k else negatives[-1] + 1e-6)


def public_outcome(row):
    """Rebuild costs only from the prompt and the displayed actual task."""
    lines = row["history"].splitlines()

    def displayed(label):
        values = [s[len(label):-1] for s in lines if s.startswith(label) and s.endswith(".")]
        require(len(values) == 1, "missing or repeated public field: " + label)
        return [] if values[0] == "empty" else values[0].split(", ")

    recipes = []
    for line in lines:
        if line.startswith("- craft "):
            match = re.fullmatch(r"- craft ([a-z ]+): requires 1 ([a-z ]+) and 1 ([a-z ]+)", line)
            require(match is not None, "unrecognized public recipe")
            obj, left, right = match.groups()
            recipes.append(Recipe(obj, (left, right), "", 0))
    target = row["tasks"]["aware"][len(TASK):-1]
    require(target in {r.output for r in recipes}, "public target missing from recipes")
    bins = displayed("Available supply bins: ")
    initial = displayed("Starting inventory: ")
    spec = EpisodeSpec("", "", 0, "", recipes, bins, initial, "", target, "")
    state = EnvState(spec, inv=initial.copy())
    for i, line in enumerate(lines):
        if line.startswith("> "):
            _, observation = state.step(line[2:])
            require(i + 1 < len(lines) and observation == lines[i + 1], "history replay mismatch")
    if any(s.startswith("Current inventory: ") for s in lines):
        require(sorted(state.inv) == sorted(displayed("Current inventory: ")), "public inventory mismatch")
    before = state.cost_to_go()
    works, after = [], []
    for action in row["actions"]:
        successor = state.copy()
        ok, _ = successor.step(action)
        works.append(ok)
        after.append(successor.cost_to_go())
    return dict(works=works, before=before, after=after, regret=[1 + v - before for v in after])


def observed(data, target, ref, tau, common=False):
    rank = np.arange(data.n)
    result = {}
    for arm, line in (("0", ref), ("1", target)):
        score = data.s[line]
        cut = tau[ref] if common else tau[line]
        p = score > cut
        f = ~p.any(1)
        a = select(p)
        k = score.argmax(1)
        b = np.where(f, k, a)
        c_a, c_b, c_k = (data.cost[rank, j] for j in (a, b, k))
        d = c_a - c_b
        require(np.array_equal(d, f * (data.cost[:, 0] - c_k)), "fallback identity")
        result.update({name + arm: val for name, val in dict(
            f=f, a=a, b=b, k=k, ca=c_a, cb=c_b, ck=c_k, d=d,
            rescue=f & (c_k < data.cost[:, 0]), worsening=f & (c_k > data.cost[:, 0]),
            tied_alternative=f & (k != 0) & (c_k == data.cost[:, 0]),
            same_argmax=f & (k == 0),
            false_accept=p & ~data.y).items()})
    delta = result["ca1"] - result["ca0"]
    gamma = result["d1"] - result["d0"]
    require(np.array_equal(gamma, delta - (result["cb1"] - result["cb0"])), "paired fallback identity")
    new = ~result["f0"] & result["f1"]
    opportunity = ~result["f0"] & (result["a0"] != 0)
    difference = data.cost[:, 0] - result["ca0"]
    result.update(delta=delta, gamma=gamma, new=new, opportunity=opportunity,
                  persistent=result["f0"] & result["f1"], avoided=result["f0"] & ~result["f1"],
                  neither=~result["f0"] & ~result["f1"],
                  harm=new & (difference > 0), cheaper=new & (difference < 0),
                  new_tie=new & (difference == 0) & opportunity, new_same=new & ~opportunity,
                  switch=result["a1"] != result["a0"], nonzero=delta != 0, increase=delta > 0,
                  avoidable_new_harm=new & (difference > 0) & result["rescue1"],
                  prevented_harm=new & (difference > 0) & (result["cb1"] <= result["ca0"]))
    require(not np.any(result["harm"] & ~opportunity), "impossible harm")
    return result


def model(x, y, games, test, event=False, min_games=5, constant=False, sample_weight=None):
    if len(set(games)) < min_games:
        return None, {"status": "insufficient games", "games": len(set(games))}
    w = weights(games) if sample_weight is None else sample_weight/sample_weight.sum()
    counts = [len(set(games[y == v])) for v in (0, 1)] if event else []
    mean = float(w @ y)
    if constant or (event and min(counts) < min_games):
        return np.full(len(test), mean), {"mean": mean, "class_games": counts,
                                         "status": "constant" if constant else "low class support"}
    pred, coefficients = fit_predict(x, y.astype(float), w, test, event)
    return pred, {**coefficients, "class_games": counts}


def means(x, shift, g, test):
    fitted = [model(x, y, g, test)[0] for y in shift.T]
    require(all(v is not None for v in fitted), "insufficient mean-fit games")
    return np.column_stack(fitted)


def gaussian_covariances(residual, w):
    bias = w @ residual
    constant = np.ptp(residual, axis=0) == 0
    bias[constant] = residual[0, constant]
    centered = residual - bias
    cov = (centered.T * w) @ centered
    sd = np.sqrt(np.diag(cov))
    outer = np.outer(sd, sd)
    corr = np.divide(cov, outer, out=np.zeros_like(cov), where=outer > 0)
    off = np.triu(outer > 0, 1)
    rho = np.clip(corr[off].mean() if off.any() else 0, -1/(N-1), 1)
    diag = np.diag(sd**2)
    return bias, sd, (diag, .9*cov+.1*diag, diag+rho*(outer-diag))


def square_root(matrix):
    require(matrix.shape == (N, N) and np.isfinite(matrix).all()
            and np.allclose(matrix, matrix.T, rtol=0, atol=1e-12), "invalid covariance")
    eig, rotation = np.linalg.eigh(matrix)
    require(eig.min() >= -1e-10 * max(1., eig.max()), "invalid covariance eigenvalue")
    root = (rotation * np.sqrt(np.maximum(eig, 0))) @ rotation.T
    deterministic = matrix.diagonal() == 0
    root[deterministic] = 0
    root[:, deterministic] = 0
    return root


def independent_probability(u, sd):
    z = np.divide(u, sd, out=np.zeros_like(u, dtype=float), where=sd > 0)
    return np.prod(np.where(sd > 0, ndtr(z), u >= 0), axis=-1)


def integrate(proposed, cut, old, w):
    passes = proposed > cut
    f = ~passes.any(1)
    first = passes.argmax(1)
    winner = proposed.argmax(1)
    q = np.bincount(first[~f], weights=w[~f], minlength=N)
    joint = np.bincount(winner[f], weights=w[f], minlength=N)
    p_f = float(joint.sum())
    require(abs(p_f + q.sum() - 1) < 1e-10, "disjoint probability mass")
    rank = q.copy()
    rank[0] += p_f
    return np.r_[p_f, q, joint, np.clip(1-rank[old], 0, 1)]


def sample_table(mu, after, cut, picked, draws, w):
    return np.array([integrate(m + r + draws, cut, p, w)
                     for m, r, p in zip(mu, after, picked, strict=True)])


def sim_geometry(x, games, shift, test, reference, cutoff_target, picked):
    oof = np.empty_like(shift)
    fold = folds(games)
    for f in range(FOLDS):
        present = fold == f
        oof[present] = means(x[~present], shift[~present], games[~present], x[present])
    residual = shift - oof
    w = weights(games)
    bias, sd, matrices = gaussian_covariances(residual, w)
    mu = means(x, shift, games, test) + bias
    results = {}
    repeats = []
    sorts = np.argsort(residual, axis=0, kind="stable")
    cum = np.cumsum(w[sorts], axis=0)
    cum[-1] = 1.
    roots = [square_root(v) for v in matrices]
    for seed in SEEDS:
        u = qmc.Sobol(N, scramble=True, seed=seed).random_base2(12)
        z = ndtri(u)
        wq = np.full(len(u), 1/len(u))
        repeat = {}
        for arm, root in zip(ARMS[:3], roots, strict=True):
            repeat[arm] = sample_table(mu, reference, cutoff_target, picked, z @ root, wq)
        sampled = np.column_stack([residual[sorts[np.searchsorted(cum[:, j], u[:, j]), j], j]
                                   for j in range(N)])
        repeat["empirical_independent"] = sample_table(mu-bias, reference, cutoff_target,
                                                       picked, sampled, wq)
        repeats.append(repeat)
    for arm in repeats[0]:
        results[arm] = (repeats[0][arm] + repeats[1][arm])/2
    results["empirical"] = sample_table(mu-bias, reference, cutoff_target, picked, residual, w)
    results["donor"] = sample_table(np.zeros_like(mu), reference, cutoff_target, picked, shift, w)
    analytic = independent_probability(cutoff_target-reference-mu, sd)
    return results, dict(bias=bias.tolist(), marginal_sd=sd.tolist(),
                         covariance=[v.tolist() for v in matrices],
                         analytic=analytic.tolist(),
                         fallback_first_scramble={a: v[:, 0].tolist() for a, v in repeats[0].items()},
                         fallback_second_scramble={a: v[:, 0].tolist() for a, v in repeats[1].items()})


def fit_factor(x, games, y, mask, test, constant=False):
    return model(x[mask], y[mask], games[mask], test, event=True, constant=constant,
                 sample_weight=weights(games)[mask])


def forecast_core(x, margin, g, y, shift, pred_x, pred_margin, pred_ref, pred_pick,
                  pred_f0, target_cut, pred_public, pred_winner):
    geom, mc = sim_geometry(x, g, shift, pred_x, pred_ref, target_cut, pred_pick)
    fall, harm, signed, rescue, delta, fits = {}, {}, {}, {}, {}, {}
    opp = ~pred_f0 & (pred_pick != 0)
    conditional_mask = y["opportunity"] & y["f1"]
    factor, fits["harm_cost"] = fit_factor(x, g, y["harm"], conditional_mask, pred_x)
    for label, source, dst in (("mean", x, pred_x), ("margin", margin, pred_margin),
                               ("visible", x[:, MARGIN_WIDTH:-1], pred_x[:, MARGIN_WIDTH:-1]),
                               ("structure", x, pred_x)):
        fall[label], fits["fallback_" + label] = model(source, y["f1"], g, dst, True,
                                                       constant=label == "mean")
        direct, fits["harm_" + label] = fit_factor(source, g, y["harm"], y["opportunity"],
                                                  dst, constant=label == "mean")
        if direct is not None:
            harm[label] = opp * direct
    signed["zero"] = np.zeros(len(pred_x))
    delta["zero"] = np.zeros(len(pred_x))
    signed["mean"], fits["gamma_mean"] = model(x, y["gamma"], g, pred_x, constant=True)
    delta["mean"], fits["delta_mean"] = model(x, y["delta"], g, pred_x, constant=True)
    signed["visible"], fits["gamma_visible"] = model(x[:, MARGIN_WIDTH:-1], y["gamma"], g, pred_x[:, MARGIN_WIDTH:-1])
    delta["visible"], fits["delta_visible"] = model(x[:, MARGIN_WIDTH:-1], y["delta"], g, pred_x[:, MARGIN_WIDTH:-1])
    signed["structure"], fits["gamma_structure"] = model(x, y["gamma"], g, pred_x)
    delta["structure"], fits["delta_structure"] = model(x, y["delta"], g, pred_x)
    d0 = {}
    d1 = {}
    if pred_public is not None:
        c0 = pred_public[np.arange(len(pred_x)), pred_pick]
        d_cost = pred_public[:, :1]-pred_public
        d0["public"] = pred_f0 * d_cost[np.arange(len(d_cost)), pred_winner]
    else:
        # Target winners are latent at prediction time. Fit on actual development
        # fallbacks with each winner, with an explicit support check per rank.
        # Reference scores and winner are observed, but its costs are still withheld.
        signed_cost, rescue_prob = [], []
        for j in range(N):
            m = y["f1"] & (y["k1"] == j)
            estimate, fits["signed_winner_" + str(j)] = model(x[m], y["d1"][m], g[m], pred_x)
            risk, fits["rescue_winner_" + str(j)] = fit_factor(x, g, y["rescue1"], m, pred_x)
            signed_cost.append(np.zeros(len(pred_x)) if j == 0 else estimate)
            rescue_prob.append(np.zeros(len(pred_x)) if j == 0 else risk)
        ref_estimate, fits["reference_cost"] = model(x[y["f0"]], y["d0"][y["f0"]],
                                                     g[y["f0"]], pred_x)
        if ref_estimate is not None:
            d0["learned"] = pred_f0 * np.clip(ref_estimate, -1, 1)
        if all(p is not None for p in signed_cost):
            d_cost = np.clip(np.column_stack(signed_cost), -1, 1)
            learned_rescue = np.column_stack(rescue_prob)
    if factor is not None:
        mc["harm_multiplier"] = (opp*factor).tolist()
    for arm, v in geom.items():
        fall[arm] = np.clip(v[:, 0], 0, 1)
        if factor is not None:
            harm[arm] = opp * fall[arm] * factor
        joint = v[:, 1+N:1+2*N]
        if pred_public is not None:
            d1[arm] = (joint*d_cost).sum(1)
            signed[arm] = d1[arm] - d0["public"]
            rescue[arm] = (joint*(d_cost > 0)).sum(1)
            delta[arm] = (v[:, 1:1+N]*pred_public).sum(1) + fall[arm]*pred_public[:, 0] - c0
        elif "learned" in d0 and all(p is not None for p in signed_cost):
            d1[arm] = (joint*d_cost).sum(1)
            signed[arm] = d1[arm]-d0["learned"]
            rescue[arm] = (joint*learned_rescue).sum(1)
    if pred_public is not None:
        # Same observable cost ordering for every fallback model, including simpler controls.
        for label, p in fall.items():
            harm[label + "_public"] = opp * (pred_public[:, 0] > c0) * p
    geometry = {**geom, "new": np.column_stack([~pred_f0*geom[a][:, 0] for a in ARMS]),
                "persistent": np.column_stack([pred_f0*geom[a][:, 0] for a in ARMS]),
                "avoided": np.column_stack([pred_f0*(1-geom[a][:, 0]) for a in ARMS]),
                "neither": np.column_stack([~pred_f0*(1-geom[a][:, 0]) for a in ARMS])}
    for name, outcomes, preds in (("d0", y["d0"], d0), ("d1", y["d1"], d1)):
        preds["zero"] = np.zeros(len(pred_x))
        preds["mean"], fits[name+"_mean"] = model(x, outcomes, g, pred_x, constant=True)
        preds["structure"], fits[name+"_structure"] = model(x, outcomes, g, pred_x)
    return dict(f1=fall, harm=harm, gamma=signed, rescue1=rescue, delta=delta, d0=d0, d1=d1,
                geometry=geometry), mc, fits


def factorized(x, games, y, destination):
    spec = (("switch", np.ones(len(games), bool)),
            ("nonzero", y["switch"]), ("increase", y["nonzero"] & y["switch"]))
    p, fits = {}, {}
    for name, eligible in spec:
        p[name], fits[name] = fit_factor(x, games, y[name], eligible, destination)
    if any(v is None for v in p.values()):
        return None, fits
    return (p["switch"]*p["nonzero"]*(2*p["increase"]-1), p), fits


def train_pair(learner, future, a, b, tau, train_public, future_public):
    g = learner.games
    shift = learner.s[a]-learner.s[b]
    y = observed(learner, a, b, tau)
    tr, ev = (structural(d, a, b, tau) for d in (learner, future))
    for d, mapping in ((learner, tr), (future, ev)):
        mapping["margin"] = np.column_stack((mapping["margin"], (d.s[b]-tau[b]).max(1)))
        mapping["structure"] = np.column_stack((mapping["structure"], (d.s[b]-tau[b]).max(1)))
    t = tr["structure"]
    e = ev["structure"]
    base = learner.s[b]
    f_base = future.s[b]
    f_picked = future.decisions(b, tau)
    f_f0 = ~(f_base > tau[b]).any(1)
    f_winner = f_base.argmax(1)
    fold = folds(g)
    outfold, outfold_geom, refits = {}, np.empty((len(g), 2)), []
    for f in range(FOLDS):
        fit = fold != f
        test = ~fit
        dest_x = np.r_[t[test], e]
        dest_m = np.r_[tr["margin"][test], ev["margin"]]
        row = {k: v[fit] for k, v in y.items()}
        oracle = None if future_public is None else np.r_[train_public[test], future_public]
        p, _, _ = forecast_core(t[fit], tr["margin"][fit], g[fit], row, shift[fit],
                              dest_x, dest_m, np.r_[base[test], f_base],
                              np.r_[y["a0"][test], f_picked], np.r_[y["f0"][test], f_f0], tau[a],
                              oracle, np.r_[y["k0"][test], f_winner])
        count = test.sum()
        for target in ("f1", "harm"):
            entry = outfold.setdefault(target, {})
            for name, values in p[target].items():
                entry.setdefault(name, np.full(len(g), np.nan))[test] = values[:count]
        refits.append({name: {k: v[count:].tolist() for k, v in p[name].items()
                              if k in ("independent", "covariance")} for name in ("f1", "harm")})
        outfold_geom[test] = p["geometry"]["covariance"][:count][:, [0, -1]]
    p, mc, fits = forecast_core(t, tr["margin"], g, y, shift, e, ev["margin"], f_base,
                                f_picked, f_f0, tau[a], future_public, f_winner)
    selections, precision = {}, {}
    for endpoint in ("f1", "harm"):
        train_losses = {}
        baseline = list(RIVALS)
        if endpoint == "harm" and train_public is not None:
            baseline.extend(name+"_public" for name in RIVALS)
        for method, v in outfold[endpoint].items():
            if np.isfinite(v).all():
                train_losses[method] = float(learner.weights @ (v-y[endpoint])**2)
        usable = [method for method in baseline if method in train_losses]
        selections[endpoint] = dict(method=min(usable, key=train_losses.__getitem__) if usable else None,
                                    losses=train_losses)
        if all(k in train_losses for k in ("independent", "covariance")):
            dif = ((outfold[endpoint]["independent"]-y[endpoint])**2 -
                   (outfold[endpoint]["covariance"]-y[endpoint])**2)
            game_means = np.array([dif[g == j].mean() for j in sorted(set(g))])
            sample = np.random.default_rng(2026122413).choice(game_means, (4000, 81)).mean(1)
            precision[endpoint] = dict(gain=float(game_means.mean()),
                                       projected_half_width_81=float(1.96*game_means.std(ddof=1)/9),
                                       development_resample_81=np.quantile(sample, [.025, .975]).tolist())
    p["components"] = {}
    p["factorized"] = {}
    evaluation_geometry = p["geometry"]["covariance"][:, [0, -1]]
    for name, x, test in (("structure", t, e),
                         ("switch_geometry", np.column_stack((t, outfold_geom[:, 1])),
                          np.column_stack((e, evaluation_geometry[:, 1]))),
                         ("fallback_geometry", np.column_stack((t, outfold_geom)),
                          np.column_stack((e, evaluation_geometry)))):
        terms, fits["factor_" + name] = factorized(x, g, y, test)
        if terms is not None:
            p["factorized"][name], p["components"][name] = terms
    arr = {k: {method: value.tolist() for method, value in v.items()} for k, v in p.items()
           if k != "components"}
    arr["components"] = {k: {method: value.tolist() for method, value in v.items()}
                         for k, v in p["components"].items()}
    audit = dict(rank_one_regret={str(k): int(v) for k, v in Counter(learner.cost[:, 0]).items()},
                 reference_rank_counts=np.bincount(y["a0"], minlength=N).tolist(),
                 new_harm_count=int(y["harm"].sum()), new_harm_games=len(set(g[y["harm"]])),
                 eligible_fallback_count=int((y["opportunity"] & y["f1"]).sum()))
    return dict(predictions=arr, mc=mc, fits=fits, selected=selections, sensitivity=refits,
                development_precision=precision, development_audit=audit)


def lock(fit, views, pins, code_sha):
    train = validate(fit, "fit")
    split = fit["roster"]
    fit_rows = {part: [r for r in train if r["game"] in split[part]]
                for part in ("learner", "calibration")}
    learn_public = np.asarray([public_outcome(r)["regret"] for r in fit_rows["learner"]])
    require(all(public_outcome(r) == r["outcome"] for r in train), "public development replay mismatch")
    test_rows = {k: validate(panel, k) for k, panel in views.items()}
    for rows in test_rows.values():
        for key in ("game", "state", "history_sha"):
            require({r[key] for r in rows}.isdisjoint(r[key] for r in train), "split leakage: "+key)
    ids = [r["id"] for r in test_rows["blind"]]
    require(all([r["id"] for r in rows] == ids for rows in test_rows.values()), "reference panel drift")
    public = {b: np.asarray([public_outcome(r)["regret"] for r in rows]) for b, rows in test_rows.items()}
    records = {}
    for model_id in MODELS:
        cal = Data(fit_rows["calibration"], model_id, True)
        learner = Data(fit_rows["learner"], model_id, True)
        tau = {p: {a: cutoff(s, cal.y, p) for a, s in cal.s.items()} for p in (10, 20)}
        pairs = {}
        for a, b in PAIRS:
            future = Data(test_rows[b], model_id)
            pairs[a+"-"+b] = train_pair(learner, future, a, b, tau[10], learn_public if a == "aware" else None,
                                         public[b] if a == "aware" else None)
        records[model_id] = dict(tau={str(k): v for k, v in tau.items()}, pairs=pairs)
    return dict(models=records, ids=ids, code_sha256=code_sha, pins=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--blind", type=Path, required=True)
    parser.add_argument("--neutral", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import json
    pins = json.loads((HERE/"input_pins.json").read_text())["pins"]
    views = {name: read_pin(getattr(args, name), pins[name]) for name in ("blind", "neutral")}
    fit = read_pin(args.fit, pins["fit"])
    restricted = {name: pins[name] for name in ("fit", "blind", "neutral")}
    print(publish(args.out, lock(fit, views, restricted, digest((HERE/"freeze.sha256").read_bytes()))))


if __name__ == "__main__":
    main()
