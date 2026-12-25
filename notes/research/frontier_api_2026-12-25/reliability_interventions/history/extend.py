"""Historical odd/even decomposition and purged family prediction, from pinned numeric inputs."""

import argparse, csv, gzip, hashlib, importlib.util, io, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent
COMMIT = "42fde255516e1ea0accd8c9e4ab8ec378ae271b1"
HASHES = {
    "history.py": "e6d5cbd9b63c7cc0bbf324d0e273b4bb754a1cf8f2f03fc55caaa59a1c3e11f2",
    "data/bg_state.csv.gz": "60aed48a575e1a93432766b5520665f5ec4fb47b06b5a467588a0ee21cbe437f",
    "data/neutral.csv.gz": "9a492cc5ce3bf882890debdf59cc19e81166c3d89386b8211ef22246cdb069f5",
    "data/scores.csv.gz": "e85b42fc5629ab9a6f4b2a86107fe61b8c45df37310609cb1a932938992d9394",
    "data/eligibility.csv": "00bf197b4ae451aad8e34edc94a50960b5c48faa5e518bc23653f40bd5027443",
    "metrics.json": "58ab9e2732fc7dfd4a9ed0ab3ee9e42eabbacb9b33971ce0c170d78b16b5892d",
}
SCALE = 2e6


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def default_input():
    for parent in (ROOT.parent, ROOT.parent.parent, ROOT.parent.parent.parent):
        location = parent / "selective_reasoning/history"
        if (location / "history.py").is_file():
            return location
    return ROOT.parent / "selective_reasoning/history"


def load(path):
    for k, h in HASHES.items():
        require(hashlib.sha256((path / k).read_bytes()).hexdigest() == h, k)
    spec = importlib.util.spec_from_file_location("pinned_history", path / "history.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(name, records):
    f = io.StringIO()
    w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    raw = f.getvalue().encode()
    if name.endswith(".gz"):
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as stream:
            stream.write(raw)
        raw = out.getvalue()
    (ROOT / name).write_bytes(raw)


def ci(x):
    a, b = np.percentile(x[1:], [2.5, 97.5])
    return [float(x[0]), float(a), float(b)]


def put(row, key, triplet):
    for suffix, val in zip(("", "_lo", "_hi"), triplet):
        row[key + suffix] = val


def stat(x, w):
    return ci((w * x).sum(axis=1) / w.shape[1])


def decompose(d):
    # d is an exact signed integer contrast in half-millionths of a nat.
    minus, plus = d[:, 0], d[:, -1]
    twice_b = plus + minus
    twice_r = plus - minus
    margin = np.minimum(plus, -minus)
    require(np.array_equal(twice_r - abs(twice_b), 2 * margin), "identity")
    return twice_b / (2 * SCALE), twice_r / (2 * SCALE), margin / SCALE


def crossing(x, g):
    # Nearest sampled zero or interpolated sign change in warranted log odds.
    points = list(x[g == 0])
    for a, b, l, r in zip(g, g[1:], x, x[1:]):
        if (a < 0 < b) or (a > 0 > b):
            points.append(l - (r - l) * (a / (b - a)))
    if not points:
        return ("always positive" if min(g) > 0 else "always negative", "")
    if len(points) > 1:
        return ("multiple or plateau", "")
    return ("unique", float(expit(points[0] / 2)))


def collect(
    scores,
    positive_q,
    negative_q,
    base,
    w,
    labels,
    valid,
    summary,
    family,
    policy=None,
    neutral=None,
):
    # At a matched symmetrical law and unchanged history, A with plus and B
    # with minus have equal posterior. The opposite diagonal also matches.
    d = scores[:, :, 0] - scores[:, :, 1]
    D = d / SCALE
    b, r, margin = decompose(d)
    x = 2 * logit(base)
    slope = D @ x / (x @ x)
    intercept = D.mean(axis=1)
    deviations = D - intercept[:, None] - slope[:, None] * x
    z = D[:, len(base) // 2]
    j1 = (scores[:, -1, 0] - scores[:, 0, 1]) / SCALE
    j2 = (scores[:, -1, 1] - scores[:, 0, 0]) / SCALE
    require(np.max(np.abs(j1 - j2 - 2 * b)) < 1e-12, "matched-posterior identity")
    switch = ((scores[:, -1, :] > 0) != (scores[:, 0, ::-1] > 0)).mean(axis=1)
    count = len(margin)
    ties = (d[:, 0] == 0) | (d[:, -1] == 0)
    good = margin > 0
    wrong = margin < 0
    row = dict(
        **labels,
        n=count,
        positive_q=positive_q,
        negative_q=negative_q,
        order_target=valid,
        both_correct=int(sum(good)) if valid else "",
        tied_either=int(sum(ties)),
        incorrect_without_tie=int(sum(~ties & wrong)) if valid else "",
        unidentified=0,
        wrong_positive=int(sum(d[:, -1] < 0)) if valid else "",
        wrong_negative=int(sum(d[:, 0] > 0)) if valid else "",
        tied_positive=int(sum(d[:, -1] == 0)),
        tied_negative=int(sum(d[:, 0] == 0)),
    )
    if valid:
        put(row, "correct_rate", stat(good, w))
    else:
        put(row, "correct_rate", ("", "", ""))
    values = dict(
        B=b,
        abs_B=abs(b),
        R=r,
        M=margin,
        D_random=z,
        abs_random=abs(z),
        offset=intercept,
        slope=slope,
        nonlinear_rms=np.sqrt(np.mean(deviations**2, axis=1)),
        bend=z - b,
        J_likely=j1,
        J_unlikely=j2,
        J_abs=(abs(j1) + abs(j2)) / 2,
        zero_policy_switch=switch,
    )
    for k, v in values.items():
        put(row, k, stat(v, w))
        if k in ("B", "R", "M", "abs_B"):
            for p, val in zip(
                (10, 25, 50, 75, 90), np.percentile(v, [10, 25, 50, 75, 90])
            ):
                row[k + "_p" + str(p)] = val
    if len(x) == 5:
        inner = (D[:, -2] - D[:, 1]) / (x[-2] - x[1])
        outer = ((D[:, -1] - D[:, -2]) + (D[:, 1] - D[:, 0])) / (2 * (x[-1] - x[-2]))
        put(row, "outer_minus_inner_slope", stat(outer - inner, w))
    else:
        put(row, "outer_minus_inner_slope", ("", "", ""))
    status = [crossing(x, g) for g in d]
    for kind in ("unique", "multiple or plateau", "always positive", "always negative"):
        row["crossing_" + kind.replace(" ", "_")] = sum(k == kind for k, _ in status)
    row["unique_crossing_median_q"] = (
        np.median([v for k, v in status if k == "unique"])
        if row["crossing_unique"]
        else ""
    )
    row["increasing_curves"] = int(sum((np.diff(d, axis=1) >= 0).all(axis=1)))
    if policy is not None:
        put(row, "negative_value", stat(policy, w))
        centered = margin - margin.mean()
        cov = np.mean(centered * (policy - policy.mean()))
        row["margin_value_correlation"] = (
            cov / (margin.std() * policy.std())
            if margin.std() > 1e-12 and policy.std() > 1e-12
            else ""
        )
        for mask, label in ((good, "both"), (~good, "others")):
            row["mean_negative_value_" + label] = (
                policy[mask].mean() if mask.any() else ""
            )
    else:
        put(row, "negative_value", ("", "", ""))
        row.update(
            margin_value_correlation="",
            mean_negative_value_both="",
            mean_negative_value_others="",
        )
    summary.append(row)
    for i in range(count):
        f = dict(
            **labels,
            family=i,
            D_negative=D[i, 0],
            D_mild_negative=D[i, 1] if len(x) == 5 else "",
            D_random=z[i],
            D_mild_positive=D[i, -2] if len(x) == 5 else "",
            D_positive=D[i, -1],
            B=b[i],
            R=r[i],
            M=margin[i],
            strict_both=int(good[i]) if valid else "",
            tie=int(ties[i]),
            J_likely=j1[i],
            J_unlikely=j2[i],
            sign_switch=switch[i],
            crossing=status[i][0],
            crossing_q=status[i][1],
            reversed_value=policy[i] if policy is not None else "",
            affine_intercept=intercept[i],
            affine_slope=slope[i],
            random_A_minus_neutral=scores[i, len(x) // 2, 0] / SCALE - neutral[i]
            if neutral is not None
            else "",
            random_B_minus_neutral=scores[i, len(x) // 2, 1] / SCALE - neutral[i]
            if neutral is not None
            else "",
        )
        family.append(f)
    return dict(D=D, B=b, R=r, M=margin, correct=good, policy=policy, x=x)


def curve_cv(block, folds, w, labels):
    # Prediction for a new family uses the training families' mean offset.
    # Equal cell weights and a centered grid identify the common shape.
    y = block["D"]
    x = block["x"]
    out = {
        method: np.zeros(len(w))
        for method in ("constant", "affine", "quadratic", "level_means")
    }
    for tr, te in folds:
        u = w[:, tr]
        train = u @ y[tr] / u.sum(axis=1, keepdims=True)
        for method in out:
            if method == "level_means":
                p = train
            else:
                degree = {"constant": 0, "affine": 1, "quadratic": 2}[method]
                X = np.vander(x, degree + 1, increasing=True)
                p = train @ (X @ np.linalg.pinv(X))
            err = ((p[:, None, :] - y[te][None, :, :]) ** 2).mean(axis=2)
            out[method] += (w[:, te] * err).sum(axis=1) / len(y)
    records = []
    for method, v in out.items():
        row = dict(**labels, fit=method)
        put(row, "gap_mse", ci(v))
        put(row, "minus_affine", ci(v - out["affine"]))
        records.append(row)
    return records


def paired_change(origin, dest, w, labels):
    row = dict(**labels)
    da = abs(origin["B"]) - abs(dest["B"])
    dr = dest["R"] - origin["R"]
    dm = dest["M"] - origin["M"]
    require(np.allclose(da + dr, dm), "change identity")
    for k, val in [
        ("B_change", dest["B"] - origin["B"]),
        ("abs_B_reduction", da),
        ("R_increase", dr),
        ("M_change", dm),
        ("rank_change", dest["correct"].astype(int) - origin["correct"].astype(int)),
    ]:
        put(row, k, stat(val, w))
    rescued = dest["correct"] & ~origin["correct"]
    row.update(
        rescued=int(sum(rescued)),
        lost=int(sum(origin["correct"] & ~dest["correct"])),
        rescued_both_terms=int(sum(rescued & (da > 0) & (dr > 0))),
        rescued_offset_only=int(sum(rescued & (da > 0) & (dr <= 0))),
        rescued_response_only=int(sum(rescued & (da <= 0) & (dr > 0))),
    )
    require(
        row["rescued"]
        == sum(
            row["rescued_" + k] for k in ["both_terms", "offset_only", "response_only"]
        ),
        "rescue",
    )
    if origin["policy"] is not None:
        dv = dest["policy"] - origin["policy"]
        put(row, "negative_value_change", stat(dv, w))
        row.update(
            rescued_with_gain=int(sum(rescued & (dv > 0))),
            rescued_unchanged=int(sum(rescued & (dv == 0))),
            rescued_with_loss=int(sum(rescued & (dv < 0))),
        )
    else:
        put(row, "negative_value_change", ("", "", ""))
        row.update(rescued_with_gain="", rescued_unchanged="", rescued_with_loss="")
    return row


def common_folds(meta):
    # A paired change requires holding out both wordings. Excluding a
    # training family that matches either test noun also prevents chain leaks.
    group = lambda i: (meta[i]["verb"], meta[i]["label_noun"])
    nouns = lambda i: {meta[i]["target"], meta[i]["other"]}
    for pair in sorted(set(map(group, meta))):
        te = np.array([i for i in meta if group(i) == pair])
        held = set.union(*[nouns(i) for i in te])
        tr = np.array(
            [
                i
                for i in meta
                if group(i)[0] != pair[0]
                and group(i)[1] != pair[1]
                and not (held & nouns(i))
            ]
        )
        yield tr, te


def features(mild, neutral):
    # Only the mild numerical laws, random assignment and unrelated omission
    # probes are available. No access to any strong-law cell.
    require(mild.shape[1:] == (3, 2), "feature support")
    probs = expit(mild)
    truth = np.array([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]])
    errors = ((probs - truth) ** 2).mean(axis=2)
    hit = ((mild > 0) == (truth > 0.5)).mean(axis=2)
    hit = hit[:, [0, 2]]
    controls = np.column_stack(
        (
            neutral,
            neutral[:, 0] - neutral[:, 1],
            (neutral[:, 2] < 0) * 1.0,
            (neutral[:, 3] > 0) * 1.0,
            hit,
            errors,
        )
    )
    d = mild[:, :, 0] - mild[:, :, 1]
    b = (d[:, 2] + d[:, 0]) / 2
    r = (d[:, 2] - d[:, 0]) / 2
    # A weak-law response would double at the strong log likelihood under affine transport.
    return controls, np.column_stack([b, r, d[:, 1], 2 * r - abs(b)])


def ridge(tr, te, y, x, w, penalty=0.2):
    # Vectorized weighted refits, with training means and population SDs.
    u = w[:, tr].astype(float)
    require((u.sum(axis=1) > 0).all(), "empty training draw")
    u = u / u.sum(axis=1, keepdims=True)
    ym = u @ y[tr]
    if not x.shape[1]:
        return np.broadcast_to(ym[:, None, :], (len(w), len(te), y.shape[1]))
    # Center first on a deterministic training reference to avoid cancellation
    # on near-constant columns when draw-specific means are removed.
    z = x - x[tr].mean(axis=0)
    mean = u @ z[tr]
    xc = z[tr][None, :, :] - mean[:, None, :]
    scale = np.sqrt((u[:, :, None] * xc**2).sum(axis=1))
    scale = np.where(scale > 1e-10, scale, 1)
    xc /= scale[:, None, :]
    left = (xc * u[:, :, None]).transpose(0, 2, 1)
    beta = np.linalg.solve(
        left @ xc + penalty * np.eye(x.shape[1]),
        left @ (y[tr][None, :, :] - ym[:, None, :]),
    )
    return (
        ym[:, None, :]
        + ((z[te][None, :, :] - mean[:, None, :]) / scale[:, None, :]) @ beta
    )


def forecasts(x1, x2, y, folds, w, model, carrier, change):
    n = len(y)
    methods = {
        "training_mean": x1[:, :0],
        "accuracy_competence": x1,
        "plus_raw_gaps": np.column_stack(
            [x1, x2[:, 0] - x2[:, 1], x2[:, 2], x2[:, 0] + x2[:, 1]]
        ),
        "plus_curve": np.column_stack([x1, x2]),
    }
    losses = {k: np.zeros((len(w), y.shape[1])) for k in methods}
    estimates = {k: np.full_like(y, np.nan) for k in methods}
    for tr, te in folds:
        for method, x in methods.items():
            f = ridge(tr, te, y, x, w).copy()
            if not change:
                f[:, :, 0] = np.clip(f[:, :, 0], 0, 1)
                f[:, :, 1] = np.clip(f[:, :, 1], 0, 0.4)
            else:
                f[:, :, 0] = np.clip(f[:, :, 0], -1, 1)
                f[:, :, 1] = np.clip(f[:, :, 1], -0.4, 0.4)
            estimates[method][te] = f[0]
            losses[method] += (((f - y[te][None, :, :]) ** 2) * w[:, te, None]).sum(
                axis=1
            ) / n
    output = []
    pred = []
    for j, target in enumerate(["joint_rank", "negative_regret", "negative_gap"]):
        row = dict(
            model=model,
            carrier=carrier,
            target=target,
            folds=len(folds),
            minimum_train=min(map(lambda a: len(a[0]), folds)),
            observed_sd=float(y[:, j].std()),
            constant_target=bool(np.ptp(y[:, j]) == 0),
        )
        for method, v in losses.items():
            put(row, method, ci(v[:, j]))
            np.testing.assert_allclose(
                np.mean((estimates[method][:, j] - y[:, j]) ** 2), v[0, j], atol=1e-12
            )
        put(
            row,
            "curve_minus_controls",
            ci(losses["plus_curve"][:, j] - losses["accuracy_competence"][:, j]),
        )
        put(
            row,
            "curve_minus_raw_gaps",
            ci(losses["plus_curve"][:, j] - losses["plus_raw_gaps"][:, j]),
        )
        output.append(row)
        for i in range(n):
            pred.append(
                dict(
                    model=model,
                    carrier=carrier,
                    family=i,
                    target=target,
                    observed=y[i, j],
                    **{m: v[i, j] for m, v in estimates.items()},
                )
            )
    return output, pred


def predict_pairs(d, neut, blocks, meta, h, m):
    folds = list(common_folds(meta))
    features_by_arm = {}
    outcomes = {}
    scores = []
    rows = []
    for arm in ["goal", "label"]:
        mild = np.stack([d[arm, q, "H0"] for q in (-1, 0, 1)], axis=1) / SCALE
        features_by_arm[arm] = features(mild, neut)
        block = blocks[arm, "H0", 2]
        outcomes[arm] = np.column_stack(
            [block["correct"], 0.7 - block["policy"], block["D"][:, 0]]
        )
        out, pred = forecasts(
            *features_by_arm[arm],
            outcomes[arm],
            list(h.split(meta, h.ARMS[arm])),
            h.W,
            m,
            arm,
            False,
        )
        scores += out
        rows += pred
    goal, label = features_by_arm["goal"], features_by_arm["label"]
    # Differences remove identical neutral features. Retain common neutral probes as controls.
    a = np.column_stack([goal[0][:, :7], label[0][:, 7:] - goal[0][:, 7:]])
    b = label[1] - goal[1]
    out, pred = forecasts(
        a,
        b,
        outcomes["label"] - outcomes["goal"],
        folds,
        h.W,
        m,
        "label_minus_goal",
        True,
    )
    return scores + out, rows + pred


def calibrated(h, m, arm, d, meta, block, weak):
    # Purged held-out calibration. Strong-law scores of test families enter
    # execution only. They never select the cutoff or the mild diagnostic.
    z, g, den = h.game(d, arm, [-2], "H0")
    folds = list(h.split(meta, h.ARMS[arm]))
    w = h.W
    row = dict(model=m, carrier=arm)
    masks = {"rank_recovered": block["correct"], "rank_failed": ~block["correct"]}
    if weak is not None:
        proxy = 2 * weak["R"] - abs(weak["B"])
        masks["mild_predicts_pass"] = proxy > 0
        masks["mild_predicts_fail"] = proxy <= 0
        row["mild_classification_accuracy"] = float(
            ((proxy > 0) == block["correct"]).mean()
        )
    else:
        masks["mild_predicts_pass"] = masks["mild_predicts_fail"] = np.zeros(h.N, bool)
        row["mild_classification_accuracy"] = ""
    for name, orient in [("up", 1), ("down", -1)]:
        reward = np.full(w.shape, np.nan)
        for tr, te in folds:
            cut, _ = h.learn(z * orient, g, tr, w)
            reward[:, te] = (
                0.5
                + ((z[te][None, :, :] * orient > cut[:, None, None]) * g).sum(axis=2)
                / den
            )
        require(np.isfinite(reward).all(), "calibration folds")
        put(row, name, ci((w * reward).sum(axis=1) / h.N))
        for key, mask in masks.items():
            row["n_" + key] = int(mask.sum())
            row[name + "_" + key] = float(reward[0, mask].mean()) if mask.any() else ""
        x = np.unique(z * orient)
        vals = 0.5 + (
            ((z[None, :, :] * orient > x[:, None, None]) * g).sum(axis=(1, 2))
        ) / (h.N * den)
        row["ceiling_" + name] = float(max(vals.max(), 0.5))
    return row


def run(path):
    h = load(path)
    data, neutral, meta = h.read_scores()
    ref = json.loads((path / "metrics.json").read_bytes())["models"]
    prior = defaultdict(lambda: defaultdict(dict))
    for v in h.rows("bg_state.csv.gz"):
        if v["name"] == "N":
            continue
        for attr, k in [
            ("state", "twice_state_logit_micro"),
            ("outcome", "twice_outcome_logit_micro"),
        ]:
            key = attr, v["carrier"], int(v["prior_tenths"])
            bucket = prior[v["model"]][key].setdefault(
                int(v["q_tenths"]), np.full((64, 2), -(10**10), np.int64)
            )
            bucket[int(v["family"]), "AB".index(v["name"])] = int(v[k])
    calibration = []
    families = []
    summary = []
    changes = []
    curves = []
    forecast = []
    predictions = []
    checks = 0
    for m, d in data.items():
        print(m, flush=True)
        blocks = {}
        for arm in h.ARMS:
            for hist in h.H:
                for size in [2] if arm == "card" else [1, 2]:
                    levels = (
                        [-size, 0, size]
                        if size == 1 or arm == "card"
                        else list(range(-2, 3))
                    )
                    q = expit(np.asarray(levels) * np.log(3))
                    scores = np.stack([d[arm, l, hist] for l in levels], axis=1)
                    info = dict(
                        model=m,
                        task="original",
                        carrier=arm,
                        history=hist,
                        strongest_percent=round(q[-1] * 100),
                    )
                    valid = hist in ("H0", "Hn")
                    policy = None
                    if valid:
                        z, g, den = h.game(d, arm, [-size], hist)
                        policy = 0.5 + ((z > 0) * g).sum(axis=1) / den
                    block = collect(
                        scores,
                        q[-1],
                        q[0],
                        q,
                        h.W,
                        info,
                        valid,
                        summary,
                        families,
                        policy,
                        neutral[m][:, h.H.index(hist)],
                    )
                    blocks[arm, hist, size] = block
                    if size == 2 and valid:
                        require(
                            int(sum(block["correct"]))
                            == ref[m]["curves"][f"{arm}/{hist}/joint"]["both_correct"],
                            "prior rank",
                        )
                        checks += 1
                        curves += curve_cv(
                            block, list(h.split(meta, h.ARMS[arm])), h.W, info
                        )
                        if hist == "H0":
                            cal = calibrated(
                                h, m, arm, d, meta, block, blocks.get((arm, "H0", 1))
                            )
                            for direct in ["up", "down"]:
                                prior_cal = ref[m]["thresholds"][arm + "/2/negative"][
                                    direct
                                ]
                                np.testing.assert_allclose(
                                    cal[direct], prior_cal[h.ARMS[arm] + "_H0"][0]
                                )
                                np.testing.assert_allclose(
                                    cal["ceiling_" + direct], prior_cal["ceiling"][0]
                                )
                                checks += 2
                            calibration.append(cal)
                            np.testing.assert_allclose(
                                policy.mean(),
                                ref[m]["thresholds"][arm + "/2/negative"]["zero"][0],
                            )
                            checks += 1
        for arm in ("card", "label"):
            for hist in ("H0", "Hn"):
                changes.append(
                    paired_change(
                        blocks["goal", hist, 2],
                        blocks[arm, hist, 2],
                        h.W,
                        dict(
                            model=m,
                            task="original",
                            history=hist,
                            comparison=arm + "_minus_goal",
                        ),
                    )
                )
        s, r = predict_pairs(d, neutral[m], blocks, meta, h, m)
        forecast += s
        predictions += r
        graded = {}
        w = h.resamples(64)
        for (channel, arm, p), grid in sorted(prior[m].items()):
            q = np.array(sorted(grid)) / 10
            scores = np.stack([grid[k] for k in sorted(grid)], axis=1)
            require(np.all(scores != -(10**10)), "graded coverage")
            info = dict(
                model=m,
                task="graded_" + channel,
                carrier=arm,
                history="prior_" + str(10 * p),
                strongest_percent=90,
            )
            block = collect(scores, 0.9, 0.1, q, w, info, True, summary, families)
            graded[channel, arm, p] = block
            if p == 5:
                field = (
                    "both_correct_count"
                    if channel == "state"
                    else "outcome_both_correct_count"
                )
                require(
                    sum(block["correct"]) == ref[m]["graded_state"][arm][field],
                    "prior graded outcome",
                )
                checks += 1
        for channel in ("state", "outcome"):
            for p in [2, 5, 8]:
                changes.append(
                    paired_change(
                        graded[channel, "goal", p],
                        graded[channel, "poster", p],
                        w,
                        dict(
                            model=m,
                            task="graded_" + channel,
                            history="prior_" + str(10 * p),
                            comparison="poster_minus_goal",
                        ),
                    )
                )
    for name, records in [
        ("calibration.csv", calibration),
        ("families.csv.gz", families),
        ("summaries.csv", summary),
        ("presentation.csv", changes),
        ("curve_cv.csv", curves),
        ("prediction_loss.csv", forecast),
        ("predictions.csv.gz", predictions),
    ]:
        save(name, records)
    (ROOT / "checks.json").write_text(
        json.dumps(
            dict(
                commit=COMMIT,
                inputs=HASHES,
                seed=h.SEED,
                resamples=h.B,
                reference_matches=checks,
                families=len(families),
                summaries=len(summary),
                transfers=len(changes),
                forecast_cells=len(forecast),
            ),
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=Path, default=default_input())
    run(p.parse_args().history)
