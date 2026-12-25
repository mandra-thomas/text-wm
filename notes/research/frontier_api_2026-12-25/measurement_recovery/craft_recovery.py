"""Aggregate-only retrospective stress tests on previously opened five-proposal menus."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from house_recovery import N, require, save

PINS = {
    "current": "2289d0e9807c7dd7a4ebd81c7561ec02844d6c15dd998c6206b855222515ec23",
    "outcomes": "cc01c28cb1ebf70c8544c4a53fb45384f98d9f10148f4ad927d6ba1d24b55150",
    "fit": "b329ae87a42cdb20a31b182da7ed66e7b5fdfc9e7cb1ce558e0b14853179a8db",
    "forecast": "4aa8349cabc9dd266c8d87912a6b4b17a95af687ddb249893173fa1f7d47a94d",
}


def checked(path, name):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[name], "input pin " + name)
    return json.loads(raw)


def weights(rows):
    g = Counter(r["game"] for r in rows)
    return np.array([1 / (len(g) * g[r["game"]]) for r in rows])


def cutoff(x, y):
    failures = x[~y]
    return np.sort(failures)[-1 - len(failures) // 10]


def sample_checks(x, y, games, model, arm):
    # Pick one query per game, with four distinct games per truth class and no reused game.
    rng = np.random.default_rng(25122026)
    groups = {g: np.flatnonzero((games == g).repeat(5)) for g in sorted(set(games))}
    eligible = [g for g, j in groups.items() if len(set(y.ravel()[j])) == 2]
    by_truth = {
        g: [ids[y.ravel()[ids] == t] for t in (0, 1)]
        for g, ids in groups.items()
        if g in eligible
    }
    idx = np.asarray(
        [
            [
                rng.choice(by_truth[g][j // 4])
                for j, g in enumerate(rng.choice(eligible, 8, replace=False))
            ]
            for _ in range(N)
        ]
    )
    scores = x.ravel()[idx]
    correct = scores * np.array([-1] * 4 + [1] * 4) > 0
    rates = [
        np.mean(
            [np.mean(x.ravel()[by_truth[g][t]] * (2 * t - 1) > 0) for g in eligible]
        )
        for t in (0, 1)
    ]
    table = []
    for needed in (6, 7, 8):

        def good(matches, needed=needed):
            c = matches.reshape(N, 2, 4).sum(-1)
            return (c.min(1) >= 3) & (c.sum(1) >= needed)

        passed = good(correct)
        standard = min(rates) >= 0.75 and sum(rates) / 2 >= needed / 8
        for mode in ("full", "one_missing", "weakest_unresolved", "strict_1nat"):
            observed = correct.copy()
            aligned = np.ones(N, bool)
            if mode == "one_missing":
                aligned[:] = False
            if mode == "weakest_unresolved":
                observed[np.arange(N), abs(scores).argmin(1)] = False
            if mode == "strict_1nat":
                observed &= abs(scores) > 1
            verdict = aligned & good(observed)
            table.append(
                {
                    "model": model,
                    "arm": arm,
                    "condition": mode,
                    "n": N,
                    "eligible_games": len(eligible),
                    "needed": needed,
                    "full_negative_accuracy": rates[0],
                    "full_positive_accuracy": rates[1],
                    "large_panel_standard": int(standard),
                    "passed": int(verdict.sum()),
                    "changed_pass_to_fail": int((passed & ~verdict).sum()),
                    "changed_fail_to_pass": int((~passed & verdict).sum()),
                    "discordant_with_standard": int((verdict != standard).sum()),
                }
            )
    return table


def possible(lo, hi):
    # First accepted proposal; if all bits can be zero, the fallback is rank one.
    mask = np.zeros_like(lo)
    mask[:, 0] = ~lo.any(1)
    reach = np.ones(len(lo), bool)
    for j in range(5):
        mask[:, j] |= reach & hi[:, j]
        reach &= ~lo[:, j]
    require(mask.any(1).all(), "empty allowed rank set")
    return mask


def mean_bounds(w, lo, hi):
    return np.array([w @ lo, w @ hi])


def pair_cov(lo, hi, w):
    a, b = lo.T[:2]
    c, d = hi.T[:2]
    return np.array([w @ (a & b) - (w @ c) * (w @ d), w @ (c & d) - (w @ a) * (w @ b)])


def missing(x, tau, mode, offset):
    if mode == "complete":
        return np.zeros_like(x, dtype=bool)
    fraction = 0.001 if mode == "random_0.1pct" else 0.01
    n = max(1, round(x.size * fraction))
    if mode == "hard_1pct":
        ids = np.argsort(abs(x - tau).ravel(), kind="stable")[:n]
    else:
        ids = np.random.default_rng(20261225 + offset).choice(x.size, n, replace=False)
    out = np.zeros(x.size, bool)
    out[ids] = True
    return out.reshape(x.shape)


def endpoint(x, tau, missing, rounding=0):
    # With decimal rounding, allow every original value within half the last place.
    eps = 0.05 if rounding else 0.0
    values = np.round(x, 1) if rounding else x
    return (values - eps > tau[1]) & ~missing, (values + eps > tau[0]) | missing


def effect_bounds(cost, rank_a, rank_b):
    diffs = cost[:, :, None] - cost[:, None, :]
    allowed = rank_a[:, :, None] & rank_b[:, None, :]
    low = np.where(allowed, diffs, np.inf).min((1, 2))
    high = np.where(allowed, diffs, -np.inf).max((1, 2))
    return low, high


def loss_gain(pi, pc, low, high, w):
    deltas = [
        (pi - y) ** 2 - (pc - y) ** 2 for y in (low.astype(float), high.astype(float))
    ]
    return mean_bounds(w, np.minimum(*deltas), np.maximum(*deltas))


def learner_donor_bounds(lo, hi, training_weight, bad):
    # Apply each possible training action index to each fixed evaluation menu.
    ranks = possible(lo, hi)
    use = (ranks[:, None, :] & bad[None, :, :]).any(-1)
    avoid = (ranks[:, None, :] & ~bad[None, :, :]).any(-1)
    return training_weight @ (~avoid), training_weight @ use


def independent_bounds(lo, hi, training_weight, bad):
    lower = training_weight @ lo
    upper = training_weight @ hi

    def forecast(probs):
        risk = bad[:, 0].astype(float)
        for j in reversed(range(5)):
            risk = probs[:, j] * bad[:, j] + (1 - probs[:, j]) * risk
        return risk

    return forecast(np.where(bad, lower, upper)), forecast(np.where(bad, upper, lower))


def sensitivity(model, record, calibration, train, test, reference):
    ws = weights(test)
    wt = weights(train)
    y = np.asarray([r["outcome"]["works"] for r in calibration])
    cost = np.asarray([r["outcome"]["regret"] for r in test])

    def scores(group, a):
        return np.array([r["scores"][model][a] for r in group])

    target = "aware"
    arms = (target, reference)
    tau = {a: cutoff(scores(calibration, a), y) for a in arms}
    require(all(record["tau"][a] == tau[a] for a in arms), "cutoff reproduction")
    chosen = {a: (scores(test, a) > tau[a]).argmax(1) for a in arms}
    base_cost = cost[np.arange(len(test)), chosen[reference]]
    harm = cost[np.arange(len(test)), chosen[target]] > base_cost
    bad = cost > base_cost[:, None]
    pred = record[target + "-" + reference]["pred"]["worse"]
    pi, pc = map(np.array, (pred["independent"], pred["covariance"]))
    goal = scores(train, target)
    target_bits = goal > tau[target]
    errors = target_bits != np.array([r["outcome"]["works"] for r in train])
    cov = pair_cov(errors, errors, wt)[0]
    controls = []
    for mode in (
        "complete",
        "random_0.1pct",
        "random_1pct",
        "hard_1pct",
        "decimal_tenth",
        "target_harm",
    ):
        evaluation = {}
        thresholds = {}
        misses = 0
        for j, arm in enumerate(arms):
            x = scores(calibration, arm)
            z = scores(test, arm)
            m, n = np.zeros_like(x, bool), np.zeros_like(z, bool)
            if mode == "target_harm":
                if j == 0:
                    n[np.arange(len(test))[harm], chosen[target][harm]] = True
            elif mode != "decimal_tenth":
                m = missing(x, tau[arm], mode, j)
                n = missing(z, tau[arm], mode, j + 10)
            misses += n.sum()
            if mode == "decimal_tenth":
                thresholds[arm] = np.array(
                    [cutoff(np.round(x, 1) - 0.05, y), cutoff(np.round(x, 1) + 0.05, y)]
                )
            else:
                thresholds[arm] = np.array(
                    [cutoff(np.where(m, v, x), y) for v in (-np.inf, np.inf)]
                )
            lo, hi = endpoint(z, thresholds[arm], n, mode == "decimal_tenth")
            require(
                np.all((lo <= (z > tau[arm])) & ((z > tau[arm]) <= hi)), "test coverage"
            )
            evaluation[arm] = possible(lo, hi)
            if j == 0:
                accepted = (lo == hi).mean()
                fixed_lo, fixed_hi = endpoint(
                    z, [tau[arm]] * 2, n, mode == "decimal_tenth"
                )
                fixed_accepted = (fixed_lo == fixed_hi).mean()
        lower, upper = effect_bounds(cost, *[evaluation[a] for a in arms])
        low, high = lower > 0, upper > 0
        require(np.all((low <= harm) & (harm <= high)), "harm coverage")
        gain = loss_gain(pi, pc, low, high, ws)
        gain_full = loss_gain(pi, pc, harm, harm, ws)[0]
        require(gain[0] - 1e-10 <= gain_full <= gain[1] + 1e-10, "forecast coverage")
        if reference == "blind":
            expected = {"gemma4-31b-it": (6, 0.000003), "qwen3.5-9b": (72, -0.000180)}[
                model
            ]
            require(
                harm.sum() == expected[0] and abs(gain_full - expected[1]) < 0.00000051,
                "historical harm comparison",
            )
        learner_missing = np.zeros_like(goal, dtype=bool)
        if mode == "target_harm":
            learner_missing[errors] = True
        elif mode != "decimal_tenth":
            learner_missing = missing(goal, tau[target], mode, 21)
        learner_lo, learner_hi = endpoint(
            goal, thresholds[target], learner_missing, mode == "decimal_tenth"
        )
        learner_truth = np.asarray([r["outcome"]["works"] for r in train])
        el = np.where(learner_truth, ~learner_hi, learner_lo)
        eh = np.where(learner_truth, ~learner_lo, learner_hi)
        lower_cov, upper_cov = pair_cov(el, eh, wt)
        require(
            lower_cov - 1e-10 <= cov <= upper_cov + 1e-10, "binary covariance coverage"
        )
        # This separate training diagnostic holds the evaluation set and reference choice fixed.
        donor = learner_donor_bounds(learner_lo, learner_hi, wt, bad)
        independent = independent_bounds(learner_lo, learner_hi, wt, bad)

        def brier(bound):
            small, large = bound
            return mean_bounds(
                ws,
                np.minimum((small - harm) ** 2, (large - harm) ** 2),
                np.maximum((small - harm) ** 2, (large - harm) ** 2),
            )

        d, i = brier(donor), brier(independent)
        controls.append(
            {
                "model": model,
                "reference": reference,
                "scheme": mode,
                "menus": len(test),
                "games": len({r["game"] for r in test}),
                "target_cutoff_low": thresholds[target][0],
                "target_cutoff_high": thresholds[target][1],
                "eval_missing": misses,
                "learner_missing": learner_missing.sum(),
                "known_acceptance": accepted,
                "fixed_cutoff_known": fixed_accepted,
                "known_harm": int((low == high).sum()),
                "harm_count": harm.sum(),
                "harm": ws @ harm,
                "harm_lower": ws @ low,
                "harm_upper": ws @ high,
                "regret_lower": ws @ lower,
                "regret_upper": ws @ upper,
                "locked_gain": gain_full,
                "gain_low": gain[0],
                "gain_high": gain[1],
                "covariance_bias_low": ws @ (pc - high),
                "covariance_bias_high": ws @ (pc - low),
                "learner_covariance": cov,
                "cov_low": lower_cov,
                "cov_high": upper_cov,
                "learner_gain_low": i[0] - d[1],
                "learner_gain_high": i[1] - d[0],
            }
        )
    for r in controls:
        require(
            r["learner_gain_low"] - 1e-10
            <= controls[0]["learner_gain_low"]
            <= r["learner_gain_high"] + 1e-10,
            "learner comparison coverage",
        )
    return controls


def main(panels, forecast_path):
    fit, current, outcomes = [
        checked(panels / k / "panel.json", k) for k in ("fit", "current", "outcomes")
    ]
    forecast = checked(forecast_path, "forecast")
    require(
        forecast["ids"]
        == [x["id"] for x in current["rows"]]
        == [x["id"] for x in outcomes["rows"]],
        "row identity",
    )
    test = [
        dict(x, outcome=y["outcome"])
        for x, y in zip(current["rows"], outcomes["rows"], strict=True)
    ]
    cal, train = (
        [r for r in fit["rows"] if r["game"] in fit["roster"][group]]
        for group in ("calibration", "learner")
    )
    require(
        len(test) == 552 and len({r["game"] for r in test}) == 81,
        "evaluation roster",
    )
    controls = []
    gates = []
    for model, record in forecast["models"].items():
        for ref in ("blind", "neutral"):
            controls.extend(sensitivity(model, record, cal, train, test, ref))
        for arm in ("aware", "blind", "neutral", "swapped"):
            x = np.array([r["scores"][model][arm] for r in test])
            y = np.array([r["outcome"]["works"] for r in test])
            games = np.array([r["game"] for r in test])
            gates.extend(sample_checks(x, y, games, model, arm))
    save("workshop_gates.csv", gates)
    save("historical_menus.csv", controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, required=True)
    args = parser.parse_args()
    main(args.panels, args.forecast)
