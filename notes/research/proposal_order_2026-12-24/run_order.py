"""Lock forecasts under three order rules, or score a locked projection."""
import argparse
import json
from pathlib import Path

import numpy as np

import forecast as parent
from evaluate import combine
from wf.conditional_forecast import digest, publish, require
from wf.research.ced_craft.common import Data, MODELS, read_pin, validate, weights
from wf.research.ced_craft.evaluate import Summary, reliability
from order_engine import ARMS, FALLS, K, METRICS, PAIRS, RULES, distributions, features, payoffs, state_codes, visible_order

HERE = Path(__file__).resolve().parent
PARENTS = "dc4cd8f39de51f5e95cc89c6d84affdc56e43421db397b2dcc89c4305cc7c9b4"
PSI = METRICS.index("gamma")
HARM = METRICS.index("new_harm")
DIRECT = ("mean", "structure", "fallback_risk")
CONTROLS = ("zero", *DIRECT, "equicorrelation", "empirical", "empirical_independent", "donor")
PRIMARY = "aware-blind"


def code_pin():
    manifest = (HERE/"freeze.sha256").read_bytes()
    for line in manifest.decode().splitlines():
        expected, file = line.split(maxsplit=1)
        require(digest((HERE/file).read_bytes()) == expected, "frozen code changed")
    return digest(manifest)


def actual_prices(rows):
    return np.array([parent.public_outcome(r)["regret"] for r in rows], float)


def pairs_from_cost(cost):
    return (cost[:, :, None] > cost[:, None, :]).astype(float)


def learned_prices(train, future, train_cost, games):
    cost = np.array([parent.model(train, y, games, future, True)[0] for y in train_cost.T]).T
    harm = np.zeros((len(future), K, K))
    for j in range(K):
        for k in range(j+1, K):
            a, b = ((train_cost[:, z] > train_cost[:, w]) for z, w in ((j, k), (k, j)))
            p, _ = parent.model(train, a, games, future, True)
            q, _ = parent.model(train, b, games, future, True)
            norm = np.maximum(1., p+q)
            harm[:, j, k], harm[:, k, j] = p/norm, q/norm
    return cost, harm


def lookup_tables(ref, order, c, h, check=False):
    return np.array([payoffs(r, o, a, b, check) for r, o, a, b in zip(ref, order, c, h, strict=True)])


def extract(table, codes):
    return table[np.arange(len(codes)), :, codes, :]


def predict(x, shift, games, costs, truth, target_fallback, rec, future, col):
    eval_x, eval_ref, eval_scores, eval_order = future
    dist, reps, analytic = distributions(x, games, shift, eval_x, eval_scores, col)
    prices, pair_risk = rec if rec is not None else learned_prices(x, eval_x, costs, games)
    tables = lookup_tables(eval_ref, eval_order, prices, pair_risk)
    event = {name: np.einsum("nk,nokm->nom", p, tables, optimize=True) for name, p in dist.items()}
    outcomes = {"psi": truth[:, 0, PSI]-truth[:, 1, PSI], "harm": truth[:, 0, HARM]}
    p = {name: {"psi": v[:, 0, PSI]-v[:, 1, PSI], "harm": v[:, 0, HARM]} for name, v in event.items()}
    for name, q in outcomes.items():
        out = np.zeros(len(eval_x))
        p.setdefault("zero", {})[name] = out
        for arm in ("mean", "structure"):
            val, _ = parent.model(x, q, games, eval_x, name == "harm", constant=arm == "mean")
            p.setdefault(arm, {})[name] = val
    f_prob, _ = parent.model(x, target_fallback, games, eval_x, True)
    # Under target order-invariant maximizers the uniform identity is exact.
    ref_tie_term = (tables[:, 0, 1, 2]-tables[:, 1, 1, 2])*(eval_ref >= 32)
    p["fallback_risk"] = {
        "psi": (f_prob-(eval_ref >= 32))*(prices[:, 0]-prices.mean(1)) + ref_tie_term,
        "harm": f_prob*tables[:, 0, 33, HARM],
    }
    simple_cost = {}
    for method in ("mean", "structure"):
        absolute = np.empty((len(eval_x), len(RULES), 4))
        for o in range(len(RULES)):
            for k in range(4):
                absolute[:, o, k], _ = parent.model(x, truth[:, o, k], games, eval_x,
                                                    constant=method == "mean")
        simple_cost[method] = absolute
    split_mc = [[np.einsum("nk,nk->n", r[arm], tables[:, 0, :, PSI]-tables[:, 1, :, PSI])
                 for arm in ("independent", "covariance")] for r in reps]
    return dist, event, p, analytic, simple_cost, split_mc


def fit_pair(rows, held, model, a, b, cut):
    tr = Data(rows, model, True)
    fut = Data(held, model)
    x, e = (features(z, a, b, cut) for z in (tr, fut))
    ref = state_codes(tr.s[b], cut[b])
    ref_future = state_codes(fut.s[b], cut[b])
    target = state_codes(tr.s[a], cut[a])
    source_f = target >= 32
    order = np.array([visible_order(r, a) for r in rows])
    future_order = np.array([visible_order(r, a) for r in held])
    t = lookup_tables(ref, order, tr.cost, pairs_from_cost(tr.cost), True)
    truth = extract(t, target)
    shift = tr.s[a]-tr.s[b]
    oracle = actual_prices(held) if a == "aware" else None
    if a == "aware":
        require(np.array_equal(actual_prices(rows), tr.cost), "learner public costs differ")
    folds = parent.folds(tr.games)
    held_out = {}
    refits = []
    for f in range(parent.FOLDS):
        use = folds != f
        need = ~use
        refit = a == "aware" and b == "blind"
        if refit:
            future = (np.r_[x[need], e], np.r_[ref[need], ref_future],
                      np.r_[tr.s[b][need], fut.s[b]], np.r_[order[need], future_order])
        else:
            future = (x[need], ref[need], tr.s[b][need], order[need])
        prices = (np.r_[tr.cost[need], oracle] if refit else tr.cost[need]) if oracle is not None else None
        rec = (prices, pairs_from_cost(prices)) if prices is not None else None
        _, _, p, _, _, _ = predict(x[use], shift[use], tr.games[use], tr.cost[use],
                                     truth[use], source_f[use], rec, future, cut[a])
        count = int(need.sum())
        for arm, vals in p.items():
            entry = held_out.setdefault(arm, {})
            for name, v in vals.items():
                entry.setdefault(name, np.empty(tr.n))[need] = v[:count]
        if refit:
            refits.append({arm: float(np.average(p[arm]["psi"][count:], weights=fut.weights))
                           for arm in ("independent", "covariance")})
    dst = (e, ref_future, fut.s[b], future_order)
    rec = (oracle, pairs_from_cost(oracle)) if oracle is not None else None
    dist, event, p, analytic, direct, mc = predict(x, shift, tr.games, tr.cost, truth, source_f, rec, dst, cut[a])
    selection = {}
    targets = {"psi": truth[:, 0, PSI]-truth[:, 1, PSI], "harm": truth[:, 0, HARM]}
    for name, y in targets.items():
        scores = {arm: float(tr.weights @ (v[name]-y)**2) for arm, v in held_out.items()}
        selection[name] = dict(method=min(CONTROLS, key=scores.__getitem__), losses=scores)
    means = np.array([targets["psi"][tr.games == g].mean() for g in sorted(set(tr.games))])
    sampler = np.random.default_rng(2026122413).choice(means, (4000, 81)).mean(1)
    return dict(distributions={k: v.tolist() for k, v in dist.items()},
                policies={k: v.tolist() for k, v in event.items()},
                direct_absolute={k: v.tolist() for k, v in direct.items()},
                estimates={arm: {k: v.tolist() for k, v in vals.items()} for arm, vals in p.items()},
                selection=selection, refits=refits, analytic=analytic.tolist(),
                development_interval=np.quantile(sampler,[.025,.975]).tolist(),
                scramble_psi=np.asarray(mc).tolist())


def forecast_summary(out, games):
    """Commit game-resampling uncertainty using forecasts and grouping alone."""
    s = Summary(np.asarray(games))
    summary = {}
    for model, contrasts in out.items():
        summary[model] = {}
        for contrast, f in contrasts.items():
            stem = f"{model}/{contrast}"
            policies = {}
            for arm, values in f["policies"].items():
                arr = np.asarray(values)
                policies[arm] = {
                    rule: {metric: s.measure(stem+"/"+arm+"/"+rule+"/"+metric, arr[:, i, j])
                           for j, metric in enumerate(METRICS)} for i, rule in enumerate(RULES)}
            prediction = {arm: {k: s.measure(stem+"/"+arm+"/"+k, np.asarray(v))
                                for k, v in terms.items()} for arm, terms in f["estimates"].items()}
            summary[model][contrast] = dict(policies=policies, prediction=prediction)
    qa, ga = (out[m][PRIMARY] for m in ("qwen3.5-9b", "gemma4-31b-it"))
    summary["gaps"] = {}
    for arm in qa["estimates"]:
        for endpoint in ("psi", "harm"):
            key = arm+"/"+endpoint
            values = np.asarray(qa["estimates"][arm][endpoint])-ga["estimates"][arm][endpoint]
            summary["gaps"][key] = s.measure("forecast/gap/"+key, values)
    for arm in qa["policies"]:
        q, g = (np.asarray(f["policies"][arm]) for f in (qa, ga))
        for i, rule in enumerate(RULES):
            for endpoint in ("gamma", "f_target"):
                key = arm+"/"+rule+"/"+endpoint
                j = METRICS.index(endpoint)
                summary["gaps"][key] = s.measure("forecast/gap/"+key, (q-g)[:, i, j])
    return summary


def fit(args, pins):
    previous = read_pin(args.previous, PARENTS)
    fit_panel = read_pin(args.fit, pins["fit"])
    fit_rows = validate(fit_panel, "fit")
    restricted = {arm: read_pin(getattr(args, arm), pins[arm]) for arm in ("blind", "neutral")}
    views = {arm: validate(panel, arm) for arm, panel in restricted.items()}
    for rows in views.values():
        require([r["id"] for r in rows] == previous["ids"], "evaluation ID changed")
        for key in ("game", "state", "history_sha"):
            require({r[key] for r in fit_rows}.isdisjoint(r[key] for r in rows), "split overlap")
    learn = [r for r in fit_rows if r["game"] in fit_panel["roster"]["learner"]]
    calibration = [r for r in fit_rows if r["game"] in fit_panel["roster"]["calibration"]]
    out = {}
    for model in MODELS:
        out[model] = {}
        cal = Data(calibration, model, True)
        cut = {a: parent.cutoff(score, cal.y) for a, score in cal.s.items()}
        require(cut == previous["models"][model]["tau"]["10"], "previous cutoff changed")
        for a, b in PAIRS:
            name = a+"-"+b
            f = fit_pair(learn, views[b], model, a, b, cut)
            old = previous["models"][model]["pairs"][name]["predictions"]["f1"]
            for arm, distribution in f["distributions"].items():
                require(np.allclose(np.asarray(distribution)[:, FALLS].sum(1), old[arm],
                                    rtol=0, atol=1e-12), "fallback marginals differ from frozen replay")
            out[model][name] = f
            print(model, name, flush=True)
    receipt = dict(ids=previous["ids"], cuts={m: previous["models"][m]["tau"]["10"] for m in MODELS},
                   pins={k: pins[k] for k in ("fit", "blind", "neutral")},
                   parent_lock=PARENTS, freeze=code_pin(), models=out,
                   forecast_summary=forecast_summary(out, [r["game"] for r in views["blind"]]))
    print(publish(args.out, receipt))


def losses(summary, key, y, forecasts, binary=False):
    out = {}
    for method, values in forecasts.items():
        p = np.array(values)
        err = p-y
        if binary:
            require(p.min() >= -1e-12 and p.max() <= 1+1e-12, "invalid event forecast")
        entry = dict(mean=summary.measure(key+"/pred/"+method, p),
                     mse=summary.measure(key+"/mse/"+method, err**2),
                     mae=summary.measure(key+"/mae/"+method, abs(err)))
        if binary:
            entry["calibration"] = reliability(y, np.clip(p, 0, 1), weights(summary.group))
        out[method] = entry
    return out


def assess(rows, lock):
    games = np.array([r["game"] for r in rows])
    summary = Summary(games)
    reports, matched = {}, {}
    for model, records in lock["models"].items():
        d = Data(rows, model, True)
        cut = lock["cuts"][model]
        reports[model] = {}
        for a, b in PAIRS:
            name = a+"-"+b
            rec = records[name]
            key = model+"/"+name
            ref, target = (state_codes(d.s[k], cut[k]) for k in (b, a))
            costs = d.cost
            orders = np.array([visible_order(r, a) for r in rows])
            t = lookup_tables(ref, orders, costs, pairs_from_cost(costs), True)
            y = extract(t, target)
            psi = y[:, 0, PSI]-y[:, 1, PSI]
            harm = y[:, 0, HARM]
            require(np.array_equal(y[:, :, METRICS.index("f_target")] > 0,
                                   np.broadcast_to((target >= 32)[:, None], (len(rows), len(RULES)))),
                    "observed fallback not order invariant")
            reports[model][name] = out = dict(
                observed={rule: {metric: summary.measure(key+"/obs/"+rule+"/"+metric, y[:, i, j])
                                 for j, metric in enumerate(METRICS)} for i, rule in enumerate(RULES)},
                psi=summary.measure(key+"/obs/psi", psi),
                psi_nonzero_games=len(set(games[abs(psi) > 1e-12])),
                target_fallback_count=int((target >= 32).sum()),
                reference_fallback_count=int((ref >= 32).sum()),
                native_harm_count=int(harm.sum()),
                native_harm_games=len(set(games[harm > 0])),
                target_fallback_tie_count=int(sum(int(s-32).bit_count() > 1 for s in target[target >= 32])),
                reference_fallback_tie_count=int(sum(int(s-32).bit_count() > 1 for s in ref[ref >= 32])),
                selection=rec["selection"], refits=rec["refits"], development_interval=rec["development_interval"],
            )
            preds = rec["estimates"]
            for metric, truth in (("psi", psi), ("harm", harm)):
                forecasts = {m: v[metric] for m, v in preds.items()}
                out[metric+"_loss"] = losses(summary, key+"/loss/"+metric, truth, forecasts, metric=="harm")
                baseline = rec["selection"][metric]["method"]
                cov = (np.asarray(forecasts["covariance"])-truth)**2
                out[metric+"_gains"] = {m: summary.measure(key+"/gain/"+metric+"/"+m,
                                                            (np.asarray(forecasts[m])-truth)**2-cov)
                                         for m in sorted({"independent", baseline})}
            out["forecast_policy"] = {}
            for arm, forecast in rec["policies"].items():
                v = np.asarray(forecast)
                out["forecast_policy"][arm] = {
                    rule: {metric: summary.measure(key+"/policy/"+arm+"/"+rule+"/"+metric, v[:, i, j])
                           for j, metric in enumerate(METRICS)}
                    for i, rule in enumerate(RULES)}
            out["policy_loss"] = {}
            for i, rule in enumerate(RULES):
                for j, metric in enumerate(METRICS[:7]):
                    pred = {m: np.asarray(v)[:, i, j] for m, v in rec["policies"].items()}
                    for m, values in rec["direct_absolute"].items():
                        v = np.asarray(values)[:, i]
                        candidates = (*v.T, v[:, 1]-v[:, 0], v[:, 3]-v[:, 2],
                                      (v[:, 1]-v[:, 0])-(v[:, 3]-v[:, 2]))
                        pred[m] = candidates[j]
                    if j >= 4:
                        pred["zero"] = np.zeros(len(rows))
                    out["policy_loss"][rule+"/"+metric] = losses(summary, key+"/pl/"+rule+"/"+metric,
                                                                  y[:, i, j], pred)
            mc = np.asarray(rec["scramble_psi"])
            out["monte_carlo"] = dict(
                analytic_independent_mae=float(d.weights @ abs(np.asarray(rec["analytic"])
                    - np.asarray(rec["distributions"]["independent"])[:, FALLS].sum(1))),
                scramble_gains=[float(d.weights @ ((v[0]-psi)**2-(v[1]-psi)**2)) for v in mc],
            )
            if name == PRIMARY:
                matched[model] = (psi, harm, preds, y, rec["policies"])
    qa, ga = matched["qwen3.5-9b"], matched["gemma4-31b-it"]
    gaps = {}
    for i, metric in enumerate(("psi", "harm", "native_gamma", "uniform_gamma", "f_target")):
        if i < 2:
            y = qa[i]-ga[i]
            paired = {m: np.asarray(qa[2][m][metric])-ga[2][m][metric] for m in qa[2]}
        else:
            rule, index = ((0, PSI), (1, PSI), (0, METRICS.index("f_target")))[i-2]
            y = qa[3][:, rule, index]-ga[3][:, rule, index]
            paired = {m: np.asarray(qa[4][m])[:, rule, index]-np.asarray(ga[4][m])[:, rule, index]
                      for m in qa[4]}
        observed = summary.measure("gap/"+metric+"/observed", y)
        forecasts = {m: summary.measure("gap/"+metric+"/forecast/"+m, v) for m, v in paired.items()}
        n = summary.totals(np.ones(len(y)))
        errors = {m: summary.totals(v-y)/n for m, v in paired.items()}
        sz = summary.ng
        cov = errors["covariance"]
        benefits = {}
        for m, v in errors.items():
            if m == "covariance":
                continue
            sims = abs(summary.draws @ v/sz)-abs(summary.draws @ cov/sz)
            benefits[m] = dict(gain=float(abs(v.mean())-abs(cov.mean())),
                               interval=np.quantile(sims,[.025,.975]).tolist())
        gaps[metric] = dict(observed=observed, forecasts=forecasts, absolute_error_gains=benefits)
    return dict(models=reports, gaps=gaps), dict(games=summary.names, metrics=summary.sufficient)


def evaluate(args, pins):
    lock = read_pin(args.lock, args.lock_sha256)
    require(lock["freeze"] == code_pin() and lock["parent_lock"] == PARENTS, "freeze or parent changed")
    rows = combine(read_pin(args.current, pins["current"]), read_pin(args.outcomes, pins["outcomes"]), lock, pins)
    metrics, per_game = assess(rows, lock)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(publish(args.out/"metrics.json", dict(**metrics, lock_sha256=args.lock_sha256, inputs=pins,
                                               code_sha256=lock["freeze"])))
    print(publish(args.out/"per_game.json", per_game))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name, paths in (("forecast", ("fit", "blind", "neutral", "previous", "out")),
                        ("evaluate", ("lock", "current", "outcomes", "out"))):
        parser = sub.add_parser(name)
        for param in paths:
            parser.add_argument("--"+param, type=Path, required=True)
        if name == "evaluate":
            parser.add_argument("--lock-sha256", required=True)
    args = ap.parse_args()
    code_pin()
    pins = json.loads((HERE/"input_pins.json").read_text())["pins"]
    (fit if args.stage == "forecast" else evaluate)(args, pins)


if __name__ == "__main__":
    main()
