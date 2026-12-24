"""Join frozen forecasts to the already-open release and compute paired game metrics."""
import argparse
import json
from pathlib import Path

import numpy as np

from wf.conditional_forecast import digest, fields, publish, require
from wf.research.ced_craft.common import Data, MODELS, identity, outcome, read_pin, validate, weights
from wf.research.ced_craft.evaluate import Summary, reliability
from wf.research.ced_craft.predict import projection

from forecast import ARMS, HERE, PAIRS, observed, public_outcome

LOCKS = {
    "blind": "786d124a456b70745ffd98672d924f126b63b4a11e34e7e38f819fe92d30ac79",
    "neutral": "b749dac053e9ba4b6172b602f440be69c2cc7bfcd292a0871654f02a36cb7e80",
}
SHIFT = ("f0", "f1", "new", "persistent", "avoided", "neither", "harm", "cheaper", "new_tie",
         "new_same", "switch", "nonzero", "increase", "opportunity", "rescue0", "rescue1",
         "avoidable_new_harm", "prevented_harm", "worsening0", "worsening1", "tied_alternative0", "tied_alternative1", "same_argmax0",
         "same_argmax1", "ca0", "ca1", "cb0", "cb1", "ck0", "ck1", "d0", "d1", "gamma", "delta")


def combine(panel, labels, lock, pins):
    rows = validate(panel, "current")
    require(lock["ids"] == [r["id"] for r in rows], "evaluation order changed after lock")
    for b in ("blind", "neutral"):
        require(projection(panel, b) == lock["pins"][b] == pins[b], "reference score or panel drift")
    fields(labels, ("role", "synthetic", "identity", "rows"))
    require(labels["role"] == "outcomes" and labels["identity"] == identity()
            and labels["synthetic"] is panel["synthetic"], "wrong labels release")
    require([r["id"] for r in labels["rows"]] == lock["ids"], "outcome order or identity mismatch")
    joined = []
    for row, label in zip(rows, labels["rows"], strict=True):
        fields(label, ("id", "outcome"))
        truth = label["outcome"]
        outcome(truth)
        require(public_outcome(row) == truth, "public evaluation replay mismatch")
        joined.append({**row, "outcome": truth})
    return joined


def m(summary, prefix, values, mask=None):
    return summary.measure(prefix, values, mask)


def score_events(summary, label, truth, forecasts, w, games, mask, selected, refits, extra=False):
    y = truth.astype(float)
    res = {"rate": m(summary, label+"/rate", y, mask),
           "count": int(np.sum(truth & mask)), "positive_games": len(set(games[truth & mask])),
           "negative_games": len(set(games[~truth & mask]))}
    losses = {}
    res["forecasts"] = {}
    for name, v in forecasts.items():
        p = np.asarray(v)
        require(p.shape == y.shape and np.isfinite(p).all() and
                p.min() >= -1e-12 and p.max() <= 1+1e-12, "bad probabilities")
        p = np.clip(p, 0, 1)
        losses[name] = (p-y)**2
        res["forecasts"][name] = dict(
            loss=m(summary, label+"/brier/"+name, losses[name], mask),
            mean=m(summary, label+"/p/"+name, p, mask),
            bins=reliability(y[mask], p[mask], weights(games[mask])) if mask.any() else [],
        )
    comparisons = {"independent": ("independent", "covariance"),
                   "selected": (selected, "covariance"),
                   "independent_public": ("independent_public", "covariance_public"),
                   "selected_public": (selected, "covariance_public")}
    res["gains"] = {}
    for k, (name, better) in comparisons.items():
        if name not in losses or better not in losses:
            continue
        gain = losses[name]-losses[better]
        rec = m(summary, label+"/gain/"+k, gain, mask)
        rec["comparator"] = name
        rec["candidate"] = better
        if k == "independent" and not extra:
            positive, negative = res["positive_games"], res["negative_games"]
            if min(positive, negative) >= 5:
                n = summary.totals(mask)
                per_game = np.divide(summary.totals(gain*mask), n, out=np.zeros_like(n), where=n > 0)
                boot = (summary.draws @ per_game)/(summary.draws @ (n > 0))
                estimate = rec["estimate"]
                rec["p_one_sided"] = float((1+((boot-estimate) >= estimate).sum())/(len(boot)+1))
            rec["refit_gains"] = [float(np.average(
                (np.asarray(r["independent"])[mask]-y[mask])**2 -
                (np.asarray(r["covariance"])[mask]-y[mask])**2, weights=w[mask]))
                for r in refits if {"independent", "covariance"} <= r.keys()] if mask.any() else []
        res["gains"][k] = rec
    return res


def score_signed(summary, label, y, forecasts):
    out = {}
    for name, v in forecasts.items():
        err = np.asarray(v)-y
        out[name] = dict(
            mse=m(summary, label+"/mse/"+name, err**2),
            mae=m(summary, label+"/mae/"+name, abs(err)),
            bias=m(summary, label+"/bias/"+name, err),
            mean=m(summary, label+"/mean/"+name, v),
        )
    if "covariance" in forecasts:
        candidate = np.asarray(forecasts["covariance"])
        out["gains"] = {}
        for name in ("independent", "zero", "mean", "visible", "structure", "parent_donor"):
            if name in forecasts:
                old = np.asarray(forecasts[name])
                out["gains"][name] = dict(
                    mse=m(summary, label+"/mse_gain/"+name, (old-y)**2-(candidate-y)**2),
                    mae=m(summary, label+"/mae_gain/"+name, abs(old-y)-abs(candidate-y)),
                )
    return out


def replay(summary, label, y, data):
    result = {}
    for name in SHIFT:
        v = y[name]
        obs = m(summary, label+"/"+name, v)
        if v.dtype == bool:
            obs["count"] = int(v.sum())
            obs["event_games"] = len(set(data.games[v]))
        result[name] = obs
    for b in ("0", "1"):
        result["false_accept"+b] = m(summary, label+"/false_accept"+b, y["false_accept"+b], ~data.y)
        result["false_accept"+b]["false_positive_candidates"] = int(y["false_accept"+b].sum())
        result["false_accept"+b]["failed_candidates"] = int((~data.y).sum())
    for k in ("a", "b", "k"):
        result["rank_counts_"+k] = [np.bincount(y[k+b], minlength=5).tolist() for b in ("0", "1")]
    result["new_harm_given_opportunity"] = m(summary, label+"/harm_opportunity", y["harm"], y["opportunity"])
    # Population factorization and mutually exclusive fallback contributions.
    require(set(np.unique(data.cost)) <= {0, 1}, "signed factorization needs binary regret")
    rate = lambda v: data.weights @ v
    ps, pt, ph = (rate(y[k]) for k in ("switch", "nonzero", "increase"))
    identity_value = float(ps*(pt/ps)*(2*ph/pt-1)) if pt and ps else 0.
    require(abs(identity_value-rate(y["delta"])) < 1e-12, "signed factorization identity")
    result["factorization"] = dict(switch=float(ps), nonzero_given_switch=float(pt/ps) if ps else None,
                                   increase_given_nonzero=float(ph/pt) if pt else None,
                                   signed=identity_value)
    result["cost_by_transition"] = {k: m(summary, label+"/contribution/"+k, y[k]*y["delta"])
                                    for k in ("persistent", "avoided", "new", "neither")}
    result["argmax_delta"] = m(summary, label+"/argmax_delta", y["ck1"]-y["ck0"])
    result["best_score_fallback_delta"] = m(summary, label+"/best_score_fallback_delta", y["cb1"]-y["cb0"])
    return result


def holm(primaries):
    order = sorted(primaries, key=lambda r: r.get("p_one_sided", 1.))
    prev = 0.
    for j, r in enumerate(order):
        prev = max(prev, min(1., (4-j)*r.get("p_one_sided", 1.)))
        r["p_holm"] = prev if "p_one_sided" in r else None


def summarize(joined, lock, parent):
    g = np.array([r["game"] for r in joined])
    summary = Summary(g)
    result, matched, primaries = {}, {}, []
    for model_id, rec in lock["models"].items():
        data = Data(joined, model_id, True)
        model_result = {}
        for a, b in PAIRS:
            pair = a+"-"+b
            prefix = model_id+"/"+pair
            record = rec["pairs"][pair]
            p = record["predictions"]
            y = observed(data, a, b, rec["tau"]["10"])
            if pair == "aware-blind":
                matched[model_id] = (y, p)
            out = dict(
                thresholds=rec["tau"],
                observed_10=replay(summary, prefix+"/replay10", y, data),
                observed_20=replay(summary, prefix+"/replay20",
                                   observed(data, a, b, rec["tau"]["20"]), data),
                observed_common=replay(summary, prefix+"/replay_common",
                                       observed(data, a, b, rec["tau"]["10"], True), data),
                development_audit=record["development_audit"],
                development_precision=record["development_precision"],
                competitor_selection=record["selected"],
            )
            for variant in ("20", "common"):
                alt = observed(data, a, b, rec["tau"]["20" if variant == "20" else "10"],
                               variant == "common")
                out["paired_vs_10_"+variant] = {k: m(summary, prefix+"/paired_"+variant+"/"+k,
                                                      alt[k].astype(float)-y[k].astype(float))
                                               for k in ("f1", "harm", "rescue1", "ca0", "ca1", "gamma")}
                for cond in ("0", "1"):
                    k = "false_accept"+cond
                    out["paired_vs_10_"+variant][k] = m(summary, prefix+"/paired_"+variant+"/"+k,
                        alt[k].astype(float)-y[k].astype(float), ~data.y)
            for ep in ("f1", "harm", "rescue1"):
                if not p[ep]:
                    continue
                selected = record["selected"].get(ep, {}).get("method")
                refits = [r.get(ep, {}) for r in record["sensitivity"]]
                out[ep] = score_events(summary, prefix+"/"+ep, y[ep], p[ep], data.weights, g,
                                       np.ones(len(g), bool), selected, refits)
                if ep in ("f1", "harm"):
                    out[ep+"_opportunity"] = score_events(summary, prefix+"/"+ep+"_opportunity", y[ep],
                                                          p[ep], data.weights, g, y["opportunity"],
                                                          selected, refits, extra=True)
                    if pair == "aware-blind" and "independent" in out[ep].get("gains", {}):
                        primaries.append(out[ep]["gains"]["independent"])
            for ep in ("new", "persistent", "avoided", "neither"):
                forecasts = {arm: np.array(p["geometry"][ep])[:, j] for j, arm in enumerate(ARMS)}
                out[ep] = score_events(summary, prefix+"/"+ep, y[ep], forecasts, data.weights, g,
                                       np.ones(len(g), bool), None, [], extra=True)
            estimates = dict(p["delta"])
            past = parent[b]["models"][model_id]["forecasts"][pair]["targets"]["cost"]["estimates"]
            estimates["parent_donor"] = past["donor_geometry"]
            estimates.update({"factor_"+k: v for k, v in p["factorized"].items()})
            out["delta"] = score_signed(summary, prefix+"/delta", y["delta"], estimates)
            out["conditional_factors"] = {}
            factor_masks = {"switch": np.ones(len(g), bool), "nonzero": y["switch"],
                            "increase": y["nonzero"] & y["switch"]}
            for term, mask in factor_masks.items():
                forecasts = {k: v[term] for k, v in p["components"].items()}
                out["conditional_factors"][term] = score_events(
                    summary, prefix+"/components/"+term, y[term], forecasts,
                    data.weights, g, mask, None, [], extra=True)
            if {"fallback_geometry", "switch_geometry"} <= p["factorized"].keys():
                change = np.asarray(p["factorized"]["fallback_geometry"])-y["delta"]
                old = np.asarray(p["factorized"]["switch_geometry"])-y["delta"]
                out["incremental_fallback_feature"] = m(
                    summary, prefix+"/delta/fallback_feature_mse_gain", old**2-change**2)
            for ep in ("gamma", "d0", "d1"):
                if p[ep]:
                    out[ep] = score_signed(summary, prefix+"/"+ep, y[ep], p[ep])
            mc = record["mc"]
            first, second = (mc["fallback_"+k+"_scramble"] for k in ("first", "second"))
            analytic = np.asarray(mc["analytic"])
            out["simulation"] = {
                "independent_analytic_mae": float(data.weights @ abs(np.asarray(p["f1"]["independent"])-analytic)),
                "independent_analytic_max": float(max(abs(np.asarray(p["f1"]["independent"])-analytic))),
                "scramble_mae": {k: float(data.weights @ abs(np.asarray(first[k])-np.asarray(second[k])))
                                 for k in first},
                "scramble_gains": [float(data.weights @ ((np.asarray(v["independent"])-y["f1"])**2-
                                                         (np.asarray(v["covariance"])-y["f1"])**2))
                                   for v in (first, second)],
            }
            if "harm_multiplier" in mc:
                factor = np.asarray(mc["harm_multiplier"])
                out["simulation"]["harm_scramble_gains"] = [
                    float(data.weights @ ((factor*np.asarray(v["independent"])-y["harm"])**2
                                         -(factor*np.asarray(v["covariance"])-y["harm"])**2))
                    for v in (first, second)]
            model_result[pair] = out
        result[model_id] = model_result
    holm(primaries)
    qa, ga = matched["qwen3.5-9b"], matched["gemma4-31b-it"]
    gaps = {}
    for ep in ("f1", "harm", "rescue1", "delta", "gamma"):
        true = qa[0][ep].astype(float) - ga[0][ep].astype(float)
        info = dict(observed=m(summary, "gap/"+ep+"/observed", true), forecasts={})
        for arm in sorted(qa[1][ep].keys() & ga[1][ep].keys()):
            pred = np.asarray(qa[1][ep][arm])-np.asarray(ga[1][ep][arm])
            error = pred-true
            signed = m(summary, "gap/"+ep+"/error/"+arm, error)
            info["forecasts"][arm] = dict(predicted=m(summary, "gap/"+ep+"/prediction/"+arm, pred),
                                          signed_error=signed, absolute_error=abs(signed["estimate"]))
        # Bootstrap the absolute error of each aggregate gap forecast on the same games.
        if {"independent", "covariance"} <= info["forecasts"].keys():
            err = {}
            for arm in info["forecasts"]:
                pred = np.asarray(qa[1][ep][arm])-np.asarray(ga[1][ep][arm])
                err[arm] = summary.totals(pred-true)/summary.totals(np.ones(len(true)))
            info["covariance_gap_gain"] = {}
            for arm, old in err.items():
                if arm == "covariance":
                    continue
                candidate = "covariance_public" if arm.endswith("_public") else "covariance"
                if candidate not in err or candidate == arm:
                    continue
                new = err[candidate]
                gain = abs(summary.draws @ old/summary.ng) - abs(summary.draws @ new/summary.ng)
                info["covariance_gap_gain"][arm] = dict(estimate=float(abs(old.mean())-abs(new.mean())),
                    interval=np.quantile(gain, [.025, .975]).tolist(), candidate=candidate)
        gaps[ep] = info
    return dict(models=result, gaps_qwen_minus_gemma=gaps), dict(games=summary.names, metrics=summary.sufficient)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forecast", "current", "outcomes", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--forecast-sha256", required=True)
    args = parser.parse_args()
    forecast = read_pin(args.forecast, args.forecast_sha256)
    require(forecast["code_sha256"] == digest((HERE/"freeze.sha256").read_bytes()), "protocol freeze changed")
    pins = json.loads((HERE/"input_pins.json").read_text())["pins"]
    panel = read_pin(args.current, pins["current"])
    labels = read_pin(args.outcomes, pins["outcomes"])
    rows = combine(panel, labels, forecast, pins)
    parent = {k: read_pin(args.parent/(k+".json"), pin) for k, pin in LOCKS.items()}
    metrics, per_game = summarize(rows, forecast, parent)
    args.out.mkdir(parents=True, exist_ok=False)
    print(publish(args.out/"per_game.json", per_game))
    print(publish(args.out/"metrics.json", dict(**metrics, input_pins=pins, parent_locks=LOCKS,
                         forecast_sha256=args.forecast_sha256, code_sha256=forecast["code_sha256"])))


if __name__ == "__main__":
    main()
