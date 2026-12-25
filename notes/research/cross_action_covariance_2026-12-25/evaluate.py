"""Join a locked forecast to the authorized current and outcome projections."""
import argparse
from pathlib import Path

import numpy as np

from forecast import ARMS, HERE, J, K, PAIRS, PINS, PRIMARY, PARENT_LOCKS, pair_variance, serial
from wf.conditional_forecast import digest, fields, publish, require
from wf.research.ced_craft.common import Data, MODELS, identity, local_targets, outcome, read_pin, validate
from wf.research.ced_craft.evaluate import Summary, reliability
from wf.research.ced_craft.predict import projection


def paired(summary, name, x, supported=True, family=False):
    rec = summary.measure(name, x)
    if not supported:
        rec.update(interval=None, suppressed="fewer than five games with either class")
    if family:
        game = summary.totals(x) / summary.totals(np.ones(len(x)))
        draw = summary.draws @ game / summary.ng
        rec["simultaneous_interval"] = np.quantile(draw, [.0125, .9875]).tolist() if rec["interval"] else None
    return rec


def score_pair(summary, d, pair, a, b, tau, saved_factor=None):
    y = local_targets(d, a, b, tau)
    old, new = d.decisions(b, tau), d.decisions(a, tau)
    rank = np.eye(5)[new]
    old_regret = d.cost[np.arange(d.n), old]
    zero = old_regret == 0
    primary = a+"-"+b == PRIMARY
    result = {"counts": {}, "losses": {}, "calibration": {}, "gains": {}, "geometry": {}, "diagnostics": {}}
    s = summary.measure
    for name, event in {**y, "equal_cost_switch": y["switch"]*(y["cost"] == 0)}.items():
        record = {"average": s(name+"/observed", event)}
        if name != "cost":
            record.update(menus=int(event.sum()), games=len(set(d.games[event == 1])),
                          negative_games=len(set(d.games[event == 0])))
        result["counts"][name] = record
    result["diagnostics"]["zero_reference_regret"] = {
        "menus": int(zero.sum()), "games": len(set(d.games[zero])),
        "harm": s("zero_reference/harm", y["worse"], zero), "rescue_count": int(y["better"][zero].sum())}
    result["diagnostics"]["nonzero_reference_regret"] = {
        "menus": int((~zero).sum()), "games": len(set(d.games[~zero])),
        "benefit": s("nonzero_reference/benefit", y["better"], ~zero)}
    for name, gg in pair["geometry"].items():
        g = np.array(gg)
        rec = result["geometry"][name] = {}
        rec["choice_brier"] = s(f"{name}/choice", ((g[:, :5]-rank)**2).sum(1))
        rec["choice_calibration"] = [reliability(rank[:, j], g[:, j], d.weights) for j in range(5)]
        rec["switch_brier"] = s(f"{name}/switch", (g[:, 5]-y["switch"])**2)
        rec["switch_calibration"] = reliability(y["switch"], g[:, 5], d.weights)
        rec["predicted_switch"] = s(f"{name}/switch_mean", g[:, 5])
        rec["predicted_fallback"] = s(f"{name}/fallback_mean", g[:, 9])
        delta = d.cost - old_regret[:, None]
        for name_y, mask in ("worse", delta > 0), ("better", delta < 0):
            oracle = (g[:, :5]*mask).sum(1)
            rec["oracle_"+name_y+"_brier"] = s(f"{name}/oracle_{name_y}", (oracle-y[name_y])**2)
            rec["oracle_"+name_y+"_mean"] = s(f"{name}/oracle_{name_y}_mean", oracle)
        rec["oracle_cost_mse"] = s(f"{name}/oracle_cost", ((g[:, :5]*delta).sum(1)-y["cost"])**2)
    ind, cov = (np.array(pair["geometry"][a]) for a in ("independent", "covariance"))
    result["gains"]["choice"] = paired(summary, "choice_gain", (((ind[:, :5]-rank)**2
                                      - (cov[:, :5]-rank)**2).sum(1)))
    support_switch = min(result["counts"]["switch"][k] for k in ("games", "negative_games")) >= 5
    result["gains"]["switch"] = paired(summary, "switch_gain",
                                       (ind[:, 5]-y["switch"])**2-(cov[:, 5]-y["switch"])**2, support_switch)
    for alt1, alt2 in (("empirical_independent", "empirical"), ("independent", "equicorrelation")):
        ig, cg = (np.array(pair["geometry"][k]) for k in (alt1, alt2))
        result["gains"][alt2+"_choice"] = paired(summary, alt2+"_choice_gain",
                                                (((ig[:, :5]-rank)**2-(cg[:, :5]-rank)**2).sum(1)))
        result["gains"][alt2+"_switch"] = paired(summary, alt2+"_switch_gain",
                                                (ig[:, 5]-y["switch"])**2-(cg[:, 5]-y["switch"])**2,
                                                support_switch)

    residual = d.s[a] - d.s[b] - np.array(pair["mu"])
    square = (residual[:, J]-residual[:, K])**2
    matrices = map(np.asarray, pair["covariance"])
    variances = [pair_variance(m) for m in matrices]
    v0, v1, v2 = [(v-square)**2 for v in variances]
    result["margin_variance"] = {"independent_loss": s("variance_independent", v0.mean(1)),
                                 "covariance_loss": s("variance_covariance", v1.mean(1)),
                                 "equicorrelation_loss": s("variance_equicorrelation", v2.mean(1)),
                                 "gain": s("variance_gain", (v0-v1).mean(1)), "pairs": {}}
    for l, (j, k) in enumerate(zip(J+1, K+1)):
        result["margin_variance"]["pairs"][f"{j}-{k}"] = {
            "observed": s(f"variance_actual/{j}-{k}", square[:, l]),
            "predicted": [float(v[l]) for v in variances],
            "gain": s(f"variance_gain/{j}-{k}", v0[:, l]-v1[:, l])}
    for target in ("worse", "better", "cost"):
        labels = y[target]
        methods = {**pair["pred"][target], **{f"ced_{k}": v for k, v in pair["rivals"][target].items()}}
        methods.update({"factorized_"+k: v[target] for k, v in pair["factorized"].items() if target in v})
        if saved_factor is not None:
            for name, values in saved_factor["components"].items():
                switch_tie = np.asarray(values["switch"])*values["nonzero"]
                inc = np.asarray(values["increase"])
                methods["previous_factorized_"+name] = {"worse": switch_tie*inc,
                    "better": switch_tie*(1-inc), "cost": saved_factor["factorized"][name]}[target]
        losses = {}
        event = target != "cost"
        supported = not event or min(result["counts"][target][k] for k in ("games", "negative_games")) >= 5
        result["losses"][target] = {}
        for name, value in methods.items():
            p = np.asarray(value)
            losses[name] = (labels-p)**2
            rec = result["losses"][target][name] = {
                ("brier" if event else "mse"): s(f"{target}/{name}/loss", losses[name]),
                "forecast": s(f"{target}/{name}/mean", p), "bias": s(f"{target}/{name}/bias", p-labels)}
            if not event:
                rec["mae"] = s(f"{target}/{name}/mae", abs(p-labels))
            else:
                result["calibration"].setdefault(target, {})[name] = reliability(labels, p, d.weights)
        contrasts = {"matched": ("independent", "covariance"),
                     "equicorrelation": ("independent", "equicorrelation"),
                     "empirical": ("empirical_independent", "empirical"),
                     "shared_fit": ("shared_independent", "shared_covariance"),
                     "factorized": ("factorized_independent", "factorized_covariance"),
                     "numeric": ("independent_alternate", "covariance_alternate")}
        if target == "worse" and pair["selected"] is not None:
            contrasts["selected_existing"] = ("ced_"+pair["selected"], "covariance")
        comparisons = result["gains"][target] = {}
        for name, (baseline, method) in contrasts.items():
            if baseline in losses and method in losses:
                diff = losses[baseline]-losses[method]
                comparisons[name] = paired(summary, f"{target}/gain/{name}", diff, supported,
                                           primary and target == "worse" and name == "matched")
                if target == "worse" and name == "matched":
                    comparisons["zero_reference"] = s("zero_reference/harm_gain", diff, zero)
                    comparisons["nonzero_reference"] = s("nonzero_reference/harm_gain", diff, ~zero)
        if target in ("worse", "better") and not pair["pred"][target]:
            comparisons["unavailable"] = "single learner class"
    for arm, terms in pair["factorized"].items():
        for target, label, eligible in (("switch", y["switch"], np.ones(d.n, bool)),
                                       ("nonzero", y["cost"] != 0, y["switch"] == 1),
                                       ("increases", y["worse"], y["cost"] != 0)):
            if target in terms:
                result["diagnostics"][f"factorized_{arm}_{target}"] = {
                    "loss": s(f"{arm}/conditional/{target}", (np.array(terms[target])-label)**2, eligible),
                    "events": int(np.asarray(label)[eligible].sum()),
                    "event_games": len(set(d.games[eligible & (label == 1)]))}
    result["rival"] = {"selected": pair["selected"], "learner_brier": pair["rival_cv"]}
    result["refit_harm_gains"] = [float(d.weights@((np.array(r["independent"])-y["worse"])**2
                                               -(np.array(r["covariance"])-y["worse"])**2))
                                 for r in pair["refits"] if len(r) == 2]
    result["diagnostics"]["forecast_numerics"] = pair["numeric"]
    if pair["high_geometry"] is not None:
        hh, hc = [np.array(pair["high_geometry"][a]) for a in ("independent", "covariance")]
        result["diagnostics"]["forecast_numerics"].update(
            high_choice_gain=float(d.weights @ (((hh[:, :5]-rank)**2-(hc[:, :5]-rank)**2).sum(1))),
            high_switch_gain=float(d.weights @ ((hh[:, 5]-y["switch"])**2-(hc[:, 5]-y["switch"])**2)),
            max_rank_change=[float(abs(l[:, :5]-u[:, :5]).max()) for l,u in ((ind, hh), (cov, hc))])
    for name in ("eig", "residual_bias", "effective_menu_n", "fold_moments", "projected_precision",
                 "residual_second_moment_by_features", "covariance"):
        result["diagnostics"][name] = pair[name]
    return result, y


def gaps(summary, all_y, forecasts, games):
    models = tuple(MODELS)
    data = {}
    pair = [forecasts[m][PRIMARY]["pred"] for m in models]
    d0, d1 = (all_y[m] for m in models)
    support = {t: all(len(set(games[y[t] == c])) >= 5 for y in (d0, d1) for c in (0, 1))
               for t in ("worse", "better")}
    for target in ("worse", "better", "cost"):
        actual = d0[target]-d1[target]
        rec = data[target] = {"observed": summary.measure(target+"/observed_gap", actual)}
        means = summary.totals(actual)/summary.totals(np.ones(len(actual)))
        errors = {}
        for arm in ("independent", "covariance", "swap"):
            if not all(arm in p[target] for p in pair):
                continue
            v = np.asarray(pair[0][target][arm])-np.asarray(pair[1][target][arm])
            rec[arm] = summary.measure(target+"/"+arm+"/predicted_gap", v)
            by_game = summary.totals(v)/summary.totals(np.ones(len(v)))
            err = by_game-means
            errors[arm] = err
            rec[arm+"_absolute_gap_error"] = float(abs(err.mean()))
        if {"independent", "covariance"} <= errors.keys():
            ind, cov = (errors[a] for a in ("independent", "covariance"))
            draw = (abs(summary.draws@ind)-abs(summary.draws@cov))/summary.ng
            rec["absolute_error_reduction"] = dict(estimate=float(abs(ind.mean())-abs(cov.mean())),
                                                   interval=np.quantile(draw, [.025, .975]).tolist()
                                                   if support.get(target, True) else None)
    if all({"independent", "covariance"} <= p["worse"].keys() for p in pair):
        dif = [((np.array(p["worse"]["independent"])-y["worse"])**2
                -(np.array(p["worse"]["covariance"])-y["worse"])**2) for p, y in zip(pair, (d0, d1))]
        data["brier_gain_interaction"] = paired(summary, "harm_gain_interaction", dif[0]-dif[1], support["worse"])
    return data


def verify_current(current, lock):
    rows = validate(current, "current")
    require(lock["ids"] == [r["id"] for r in rows], "forecast identity mismatch")
    for b, pin in lock["views"].items():
        require(projection(current, b) == pin, "withheld reference scores or identity changed")
    return rows


def combine(rows, labels, synthetic):
    fields(labels, ("rows", "identity", "role", "synthetic"))
    require(labels["role"] == "outcomes" and labels["identity"] == identity() and
            labels["synthetic"] is synthetic, "wrong outcome release")
    joined = []
    for row, label in zip(rows, labels["rows"], strict=True):
        fields(label, ("id", "outcome"))
        require(label["id"] == row["id"], "outcome identity mismatch")
        outcome(label["outcome"])
        joined.append({**row, "outcome": label["outcome"]})
    return joined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("forecast", "current", "outcomes", "fallback-lock", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--forecast-sha", required=True)
    args = p.parse_args()
    lock = read_pin(args.forecast, args.forecast_sha)
    require(lock["freeze"] == digest((HERE/"freeze.sha256").read_bytes()) and lock["fit"] == PINS["fit"]
            and lock["views"] == {b: PINS[b] for b in PARENT_LOCKS}
            and lock["parent_locks"] == PARENT_LOCKS, "prediction custody mismatch")
    fallback_pin = "dc4cd8f39de51f5e95cc89c6d84affdc56e43421db397b2dcc89c4305cc7c9b4"
    fallback = read_pin(args.fallback_lock, fallback_pin)
    require(fallback["ids"] == lock["ids"] and fallback["pins"] ==
            {"fit": lock["fit"], **lock["views"]}, "earlier factorized comparator input mismatch")
    panel = read_pin(args.current, PINS["current"])
    rows = verify_current(panel, lock)
    rows = combine(rows, read_pin(args.outcomes, PINS["outcomes"]), panel["synthetic"])
    metrics = {"forecast_sha256": args.forecast_sha, "current_sha256": PINS["current"],
               "outcomes_sha256": PINS["outcomes"], "prior_factorized_forecast_sha256": fallback_pin, "models": {}}
    game, all_y = {}, {}
    for m, models in lock["models"].items():
        d = Data(rows, m, True)
        metrics["models"][m], game[m] = {}, {}
        for a, b in PAIRS:
            k = a+"-"+b
            print(f"Evaluating {m} {k}", flush=True)
            stats = Summary(d.games)
            saved = fallback["models"][m]
            require(saved["tau"]["10"] == models["tau"], "earlier factorized threshold mismatch")
            saved = saved["pairs"].get(k)
            results, y = score_pair(stats, d, models[k], a, b, models["tau"],
                                    None if saved is None else saved["predictions"])
            metrics["models"][m][k] = results
            game[m][k] = stats.sufficient
            if k == PRIMARY:
                all_y[m] = y
    stats = Summary(d.games)
    metrics["qwen_minus_gemma"] = gaps(stats, all_y, lock["models"], d.games)
    game["qwen_minus_gemma"] = stats.sufficient
    args.out.mkdir(mode=0o700)
    publish(args.out/"metrics.json", serial(metrics))
    publish(args.out/"per_game.json", serial(dict(games=stats.names, models=game)))


if __name__ == "__main__":
    main()
