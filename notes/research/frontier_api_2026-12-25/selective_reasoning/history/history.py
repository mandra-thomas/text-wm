"""Independent numeric replay using paired decimal scores, no model access."""

from collections import defaultdict
from pathlib import Path
import csv, gzip, json, hashlib
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
H = ["H0", "Hn", "Hf", "Hs"]
ARMS = {"goal": "verb", "card": "card", "label": "label_noun"}
N = 96
SEED = 25122026
B = 500


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(name):
    f = gzip.open if name.endswith(".gz") else open
    with f(D / name, "rt", newline="") as h:
        yield from csv.DictReader(h)


def write(name, records):
    with (ROOT / (name + ".csv")).open("w", newline="") as h:
        writer = csv.DictWriter(h, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def resamples(n):
    gen = np.random.default_rng(SEED + n)
    return np.vstack(
        [np.ones(n, int), gen.multinomial(n, np.ones(n) / n, size=B)]
    ).astype(np.int32)


W = resamples(N)


def summary(a):
    pair = np.percentile(a[1:], [2.5, 97.5])
    return [float(a[0]), *pair.tolist()]


def stat(x, weights=W):
    return summary((weights * x).sum(axis=1) / weights.shape[1])


def read_scores():
    m = list(rows("eligibility.csv"))
    data = defaultdict(
        lambda: defaultdict(lambda: np.full((N, 2), -(10**10), dtype=np.int64))
    )
    metadata = {}
    for r in rows("scores.csv.gz"):
        i = int(r["item"])
        k = r["arm"], int(r["level"]), r["hist"]
        a = {j: r[j] for j in ("target", "other", "verb", "card", "label_noun")}
        require(metadata.setdefault(i, a) == a, "metadata")
        for j, label in enumerate("AB"):
            require(data[r["model"]][k][i, j] == -(10**10), "duplicate")
            data[r["model"]][k][i, j] = int(r[label])
    neutral = {v["model"]: np.full((N, 4), np.nan) for v in m}
    for r in rows("neutral.csv.gz"):
        i, j = int(r["item"]), int(r["history"])
        require(np.isnan(neutral[r["model"]][i, j]), "duplicate neutral")
        neutral[r["model"]][i, j] = float(r["logit"])
    for key, v in data.items():
        require(
            len(v) == 52
            and all(np.all(val != -(10**10)) for val in v.values())
            and np.isfinite(neutral[key]).all(),
            "complete rows",
        )
    return data, neutral, metadata


def split(meta, feature):
    for x in sorted({r[feature] for r in meta.values()}):
        test = np.array([i for i in range(N) if meta[i][feature] == x])
        words = {meta[i][k] for i in test for k in ("target", "other")}
        train = np.array(
            [
                i
                for i in range(N)
                if meta[i][feature] != x
                and not words.intersection((meta[i]["target"], meta[i]["other"]))
            ]
        )
        require(
            len(train) > 0 and len(test) > 0 and len(train) + len(test) < N, "purge"
        )
        yield train, test


def game(d, arm, levels, h):
    present, absent = {"H0": (1, 1), "Hn": (3, 10)}[h]
    scores = np.column_stack([d[arm, l, h] for l in levels])
    k = np.array(
        [
            v
            for l in levels
            for v in (
                {2: (18, 2), -2: (2, 18), 1: (15, 5), -1: (5, 15), 0: (10, 10)}[l]
            )
        ]
    )
    gain = present * k - absent * (20 - k)
    den = 40 * (present + absent) * len(levels)
    check = (present * k + absent * (20 - k)) / (20 * (present + absent) * len(levels))
    np.testing.assert_allclose(
        gain / den,
        check * (present * k / (present * k + absent * (20 - k)) - 0.5),
        atol=1e-15,
    )
    return scores, gain, den


def learn(z, g, train, w):
    # Use only observed training scores as strict cutoffs. Equal scores move together.
    x = z[train].ravel()
    order = x.argsort(kind="stable")
    index = np.r_[0, 1 + np.flatnonzero(np.diff(x[order]))]
    values = x[order][index]
    total = w[:, train[order // len(g)]]
    seen = np.add.reduceat(total, index, axis=1) > 0
    delta = np.add.reduceat(total * g[order % len(g)].astype(np.int32), index, axis=1)
    best = delta.sum(axis=1, keepdims=True) - np.cumsum(delta, axis=1, dtype=np.int32)
    best[~seen] = -(2**28)
    priority = np.lexsort((values, abs(values)))
    idx = priority[np.argmax(best[:, priority], axis=1)]
    gain = best[np.arange(len(w)), idx]
    return np.where(gain > 0, values[idx], np.iinfo(np.int64).max), np.maximum(gain, 0)


def value(z, g, den, t, w):
    actions = z[None, :, :] > t[:, None, None]
    return 0.5 + (actions * g * w[:, :, None]).sum(axis=(1, 2)) / (N * den)


def evaluate(d, arm, levels, folds, orientation):
    x, g, den = game(d, arm, levels, "H0")
    z = orientation * x
    t, gain = learn(z, g, np.arange(N), W)
    empirical = value(z, g, den, t, W)
    np.testing.assert_allclose(empirical, 0.5 + gain / (den * N))
    # Exhaustively try every strict cutoff without any sorting or trained choice.
    brute = 0.5 + max(0, max((g * (z > k)).sum() for k in np.unique(z))) / (den * N)
    require(abs(brute - empirical[0]) < 1e-14, "enumeration mismatch")
    out = {
        "ceiling": summary(empirical),
        "cutoff_on_signed_score": None if gain[0] == 0 else t[0] / 2e6,
    }
    for feature, groups in folds.items():
        held = np.full((len(W), N), np.iinfo(np.int64).max)
        for train, test in groups:
            threshold, _ = learn(z, g, train, W)
            held[:, test] = threshold[:, None]
        for h in ["H0", "Hn"]:
            sx, sg, den2 = game(d, arm, levels, h)
            reward = (
                (orientation * sx[None, :, :] > held[:, :, None]) * sg * W[:, :, None]
            ).sum(axis=(1, 2))
            out[feature + "_" + h] = summary(0.5 + reward / (N * den2))
        if len(levels) == 2:
            for l in levels:
                xx, gg, dd = game(d, arm, [l], "H0")
                reward = (
                    (orientation * xx[None, :, :] > held[:, :, None])
                    * gg
                    * W[:, :, None]
                ).sum(axis=(1, 2))
                out[feature + "_common_test_" + str(l)] = summary(
                    0.5 + reward / (N * dd)
                )
    return out


def thresholds(model, d, metadata):
    out = {}
    for arm, word in ARMS.items():
        folds = {k: list(split(metadata, k)) for k in sorted(set(["verb", word]))}
        for size in [1, 2] if arm != "card" else [2]:
            for name, levels in [
                ("positive", [size]),
                ("negative", [-size]),
                ("common", [size, -size]),
            ]:
                key = f"{arm}/{size}/{name}"
                z, g, den = game(d, arm, levels, "H0")
                out[key] = dict(
                    zero=stat(0.5 + ((z > 0) * g).sum(axis=1) / den),
                    oracle=0.5 + g.clip(min=0).sum() / den,
                    up=evaluate(d, arm, levels, folds, 1),
                    down=evaluate(d, arm, levels, folds, -1),
                )
    return out


def house_curves(d, neutral):
    records = {}
    for arm in ARMS:
        levels = [-2, 0, 2] if arm == "card" else [-2, -1, 0, 1, 2]
        for hi, h in enumerate(H):
            gaps = []
            for l in levels:
                x = d[arm, l, h] / 2e6
                a, b = x.T
                g = a - b
                gaps.append(g)
                c = dict(
                    A=stat(a),
                    B=stat(b),
                    A_minus_neutral=stat(a - neutral[:, hi]),
                    B_minus_neutral=stat(b - neutral[:, hi]),
                    gap=stat(g),
                    abs_gap=stat(abs(g)),
                    ties=int(sum(g == 0)),
                    positive=int(sum(g > 0)),
                    negative=int(sum(g < 0)),
                )
                if hi < 2:
                    c["normative_gap"] = 2 * l * np.log(3)
                    if hi == 0:
                        n = d[arm, l, "Hn"] / 2e6
                        c["H0_Hn_secant_A"] = stat((a - n[:, 0]) / np.log(10 / 3))
                        c["H0_Hn_secant_B"] = stat((b - n[:, 1]) / np.log(10 / 3))
                        c["H0_Hn_secant_neutral"] = stat(
                            (neutral[:, 0] - neutral[:, 1]) / np.log(10 / 3)
                        )
                        c["A_minus_B_secant"] = stat(
                            (g - (n[:, 0] - n[:, 1])) / np.log(10 / 3)
                        )
                records[f"{arm}/{h}/{l}"] = c
            if hi < 2:
                norm = np.array(levels) * 2 * np.log(3)
                slope = np.asarray(gaps).T @ norm / (norm @ norm)
                ok = (gaps[0] < 0) & (gaps[-1] > 0)
                records[f"{arm}/{h}/joint"] = dict(
                    both_correct=int(ok.sum()),
                    rate=stat(ok),
                    tied_either=int(sum((gaps[0] == 0) | (gaps[-1] == 0))),
                    unidentified=0,
                    slope=stat(slope),
                    midpoint_curvature=stat(
                        (gaps[0] + gaps[-1]) / 2 - gaps[levels.index(0)]
                    ),
                )
    return records


def fit(x, y, offset):
    def score(t):
        return ((expit(t * x + offset) - y) * x).sum()

    return (
        0
        if score(0) >= 0
        else 100
        if score(100) <= 0
        else brentq(score, 0, 100, xtol=1e-12)
    )


def mitigation(d, neutral):
    L = (
        np.array([[d["goal", q, h] for q in range(-2, 3)] for h in H]).transpose(
            2, 0, 1, 3
        )
        / 2e6
    )
    A = neutral[:, :, None, None]
    q = np.arange(-2, 3)[None, None, :, None]
    oracle = q * np.log(3) * np.array([1.0, -1.0])
    prior = np.array([0.5, 3 / 13, 0, 1])[None, :, None, None]
    truth = prior * np.exp(oracle) / (1 - prior + prior * np.exp(oracle))
    contrast = L[:, :, :, 0] - L[:, :, :, 1]
    P = (contrast - contrast[:, :, ::-1])[:, :, :, None] * np.array([0.25, -0.25])
    p = {
        k: np.zeros_like(L)
        for k in ["ordinary", "projected", "mean_update", "blind", "rule"]
    }
    for test in [np.arange(48), np.arange(48, 96)]:
        train = (test + 48) % 96
        a = fit(A[train], prior, 0)
        p["blind"][test] = expit(a * A[test])
        p["rule"][test] = expit(a * A[test] + oracle)
        for name, arr in [
            ("projected", P),
            ("ordinary", L - A),
            ("mean_update", np.broadcast_to(P[train].mean(0), P.shape)),
        ]:
            b = fit(arr[train], truth, a * A[train])
            p[name][test] = expit(a * A[test] + b * arr[test])
    out = {}
    for name, pred in p.items():
        loss = (pred - truth) ** 2
        regret = np.maximum(0.5, truth) - np.where(pred > 0.5, truth, 0.5)
        by = lambda x: dict(
            open_nonzero=x[:, :2, [0, 1, 3, 4]].mean(axis=(1, 2, 3)),
            negative=x[:, :2, :2].mean(axis=(1, 2, 3)),
            positive=x[:, :2, 3:].mean(axis=(1, 2, 3)),
            settled=x[:, 2:].mean(axis=(1, 2, 3)),
            random_open=x[:, :2, 2].mean(axis=(1, 2)),
        )
        out[name] = {k: float(v.mean()) for k, v in by(loss).items()}
        out[name]["open_regret"] = float(by(regret)["open_nonzero"].mean())
        out[name]["random_open_shift"] = float(
            abs(pred[:, :2, 2] - p["blind"][:, :2, 2]).mean()
        )
        out[name]["positive_open_regret"] = float(by(regret)["positive"].mean())
        out[name]["negative_open_regret"] = float(by(regret)["negative"].mean())
        out[name]["settled_shift"] = float(abs(pred[:, 2:] - p["blind"][:, 2:]).mean())
        out[name]["paired_loss_minus_projection_fixed_fit"] = stat(
            by(loss - (p["projected"] - truth) ** 2)["open_nonzero"]
        )
    return out


def state_curves():
    raw = defaultdict(dict)
    outcomes = defaultdict(dict)
    for r in rows("bg_state.csv.gz"):
        k = (r["carrier"], int(r["prior_tenths"]), int(r["q_tenths"]), r["name"])
        v = raw[r["model"]].setdefault(k, np.full(64, np.nan))
        i = int(r["family"])
        require(np.isnan(v[i]), "duplicate prior cell")
        v[i] = int(r["twice_state_logit_micro"]) / 2e6
        outcomes[r["model"]].setdefault(k, np.full(64, np.nan))[i] = (
            int(r["twice_outcome_logit_micro"]) / 2e6
        )
    weights = resamples(64)
    describe = lambda x: stat(x, weights)
    out = {}
    for model, d in raw.items():
        require(
            len(d) == 50 and all(np.isfinite(v).all() for v in d.values()),
            "prior coverage",
        )
        result = out[model] = {}
        for carrier in ("goal", "poster"):

            def at(q, s):
                return np.stack([d[carrier, j, q, s] for j in (2, 5, 8)], axis=1)

            def slope(x):
                return (x[:, 2] - x[:, 0]) / (2 * np.log(4))

            def bend(x):
                return x[:, 1] - (x[:, 0] + x[:, 2]) / 2

            neutral = at(5, "N")
            curves = {}
            for q, s in [(5, "N")] + [(q, s) for q in [1, 5, 9] for s in "AB"]:
                x = at(q, s)
                oracle = logit(np.array([0.2, 0.5, 0.8])) + logit(q / 10) * (
                    1 if s == "A" else -1
                )
                dx = x - neutral
                curves[f"{q}/{s}"] = dict(
                    state_log_odds=[describe(y) for y in x.T],
                    minus_neutral=[describe(y) for y in dx.T],
                    normative_logits=oracle.tolist(),
                    slope=describe(slope(x)),
                    slope_minus_neutral=describe(slope(dx)),
                    midpoint_bend=describe(bend(x)),
                    bend_minus_neutral=describe(bend(dx)),
                    middle_shift=describe(dx[:, 1]),
                    stronger_prior_higher=describe(x[:, 2] > x[:, 0]),
                    monotone=describe(np.all(np.diff(x, axis=1) > 0, axis=1)),
                    tied_endpoints=int(sum(x[:, 2] == x[:, 0])),
                    reverse_prior=int(sum(x[:, 2] < x[:, 0])),
                    probability_bend=describe(bend(expit(x))),
                    oracle_probability_bend=float(bend(expit(oracle[None, :]))[0]),
                )
            gaps = {}
            for q in (1, 5, 9):
                ga = at(q, "A") - at(q, "B")
                gaps[str(q)] = dict(
                    mean_by_prior=[describe(v) for v in ga.T],
                    normative_gap=2 * logit(q / 10),
                    slope=describe(slope(ga)),
                    curvature=describe(bend(ga)),
                    mean_absolute_shift_at_middle=describe(abs(ga[:, 1])),
                    ties=[int(sum(v == 0)) for v in ga.T],
                    correct_by_prior=[int(sum(v * np.sign(q - 5) > 0)) for v in ga.T]
                    if q != 5
                    else None,
                )
            reliability = [1, 3, 5, 7, 9]
            g = np.stack(
                [d[carrier, 5, q, "A"] - d[carrier, 5, q, "B"] for q in reliability],
                axis=1,
            )
            xs = 2 * logit(np.array(reliability) / 10)
            outcome = outcomes[model]
            action_gaps = np.stack(
                [
                    outcome[carrier, 5, q, "A"] - outcome[carrier, 5, q, "B"]
                    for q in reliability
                ],
                axis=1,
            )
            good_state = (g[:, 0] < 0) & (g[:, -1] > 0)
            good_action = (action_gaps[:, 0] < 0) & (action_gaps[:, -1] > 0)
            action = {}
            for q in (1, 5, 9):
                da = {}
                for s in "AB":
                    x = np.stack([outcome[carrier, p, q, s] for p in (2, 5, 8)], axis=1)
                    nu = np.stack(
                        [outcome[carrier, p, 5, "N"] for p in (2, 5, 8)], axis=1
                    )
                    target = 0.8 * expit(
                        logit(np.array([0.2, 0.5, 0.8]))
                        + logit(q / 10) * (1 if s == "A" else -1)
                    )
                    da[s] = dict(
                        outcome_log_odds=[describe(y) for y in x.T],
                        minus_neutral=[describe(y) for y in (x - nu).T],
                        oracle_logits=logit(target).tolist(),
                        slope=describe(slope(x)),
                        oracle_slope=float(slope(logit(target)[None, :])[0]),
                        midpoint_bend=describe(bend(x)),
                        oracle_bend=float(bend(logit(target)[None, :])[0]),
                    )
                action[str(q)] = da
            result[carrier] = dict(
                outcome_curves=action,
                outcome_gap_mean=[describe(v) for v in action_gaps.T],
                outcome_both_correct=describe(good_action),
                outcome_both_correct_count=int(good_action.sum()),
                outcome_tied_either=int(
                    sum((action_gaps[:, 0] == 0) | (action_gaps[:, -1] == 0))
                ),
                state_minus_outcome_correct=describe(
                    good_state.astype(int) - good_action.astype(int)
                ),
                state_only=int(sum(good_state & ~good_action)),
                outcome_only=int(sum(good_action & ~good_state)),
                curves=curves,
                gaps=gaps,
                five_level_reliability_slope=describe(g @ xs / (xs @ xs)),
                five_level_gaps=[describe(v) for v in g.T],
                both_correct=describe((g[:, 0] < 0) & (g[:, -1] > 0)),
                both_correct_count=int(sum((g[:, 0] < 0) & (g[:, -1] > 0))),
            )
    return out


def validate(all_results):
    ref = json.loads((D / "references.json").read_text())
    checks = {}
    for cat in ["orientation", "absolute", "wording", "mitigation"]:
        diff = []
        if cat == "mitigation":
            for m, methods in ref[cat].items():
                for k, regions in methods.items():
                    for r, y in regions.items():
                        diff.append(abs(all_results[m]["mitigation"][k][r] - y))
        else:
            for row in ref[cat]:
                model = row["model"]
                arm = row.get("arm", "goal")
                side = "positive" if int(row["level"]) > 0 else "negative"
                block = all_results[model]["thresholds"][f"{arm}/2/{side}"]
                if cat == "orientation":
                    observed = block[row["policy"]]["verb_" + row["history"]][0]
                elif row["rule"] == "zero":
                    observed = block["zero"][0]
                else:
                    rule, sign = row["rule"].split("_")
                    observed = block[sign][
                        "ceiling"
                        if rule == "ceiling"
                        else row.get("group", "verb") + "_H0"
                    ][0]
                error = abs(observed - float(row["value"]))
                if error > 1e-8:
                    print("mismatch", row, observed)
                diff.append(error)
        checks[cat] = dict(n=len(diff), max_delta=max(diff))
        require(max(diff) <= 1e-8, cat)
    return checks


def main():
    for line in (ROOT / "INPUTS.sha256").read_text().splitlines():
        digest, name = line.split()
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
            "source checksum",
        )
    data, neutral, meta = read_scores()
    results = {}
    for m, v in data.items():
        print("replay", m, flush=True)
        results[m] = dict(
            thresholds=thresholds(m, v, meta),
            curves=house_curves(v, neutral[m]),
            mitigation=mitigation(v, neutral[m]),
        )
    checks = validate(results)
    for m, v in json.loads((D / "references.json").read_text())[
        "archived_refit_intervals"
    ].items():
        results[m]["archived_refit_intervals"] = v
    print(checks)
    bg = state_curves()
    for m, res in results.items():
        res["graded_state"] = bg[m]
    pb = {}
    for k, v in json.loads((D / "paper_b.json").read_text()).items():
        delta = float(np.mean(v["seed_differences"]))
        np.testing.assert_allclose(
            delta, v["weighted_seed95"][0] - v["matched_seed95"][0], atol=1e-12
        )
        pb[k] = dict(
            n=len(v["seed_differences"]),
            difference=delta,
            weighted=v["weighted_seed95"][0],
            matched=v["matched_seed95"][0],
            simultaneous=v["difference_seed95_simultaneous"][1:],
        )
    summary_rows = []
    for m, a in results.items():
        for arm in ARMS:
            r = a["thresholds"][arm + "/2/negative"]
            p = a["thresholds"][arm + "/2/positive"]
            c = a["thresholds"][arm + "/2/common"]
            g = a["curves"][arm + "/H0/joint"]
            summary_rows.append(
                dict(
                    model=m,
                    carrier=arm,
                    both_correct=g["both_correct"],
                    ties=g["tied_either"],
                    negative_zero=r["zero"][0],
                    negative_up=r["up"]["ceiling"][0],
                    negative_down=r["down"]["ceiling"][0],
                    positive_up=p["up"]["ceiling"][0],
                    negative_held_up=r["up"]["verb_H0"][0],
                    negative_held_down=r["down"]["verb_H0"][0],
                    negative_word_held_up=r["up"][ARMS[arm] + "_H0"][0],
                    negative_held_down_noisy=r["down"]["verb_Hn"][0],
                    common_up=c["up"]["ceiling"][0],
                    common_held_up=c["up"]["verb_H0"][0],
                    common_down=c["down"]["ceiling"][0],
                    common_held_down=c["down"]["verb_H0"][0],
                    common_held_up_positive=c["up"]["verb_common_test_2"][0],
                    common_held_up_negative=c["up"]["verb_common_test_-2"][0],
                )
            )
    write("payoff", summary_rows)
    out = dict(
        seed=SEED,
        resamples=B,
        interval_order=["estimate", "p2.5", "p97.5"],
        checks=checks,
        models=results,
        paper_b=pb,
    )
    (ROOT / "metrics.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
