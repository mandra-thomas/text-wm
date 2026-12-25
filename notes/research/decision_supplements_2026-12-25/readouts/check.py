"""Offline replay. Requires Python 3.10+, NumPy, SciPy. Run with assertions enabled."""

import json, numpy as np
from functools import lru_cache
from pathlib import Path
from scipy.stats import beta

if not __debug__:
    raise RuntimeError("Run without -O so all numerical checks execute.")
HERE = Path(__file__).resolve().parent


def load(k):
    return json.loads((HERE / (k + ".json")).read_text())


def same(x, y):
    if isinstance(y, dict):
        assert set(x) == set(y)
        for k in y:
            same(x[k], y[k])
    elif isinstance(y, str):
        assert x == y
    else:
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def word_iv(pt, ds):
    return {"estimate": float(pt), "ci": np.percentile(ds, [2.5, 97.5]).tolist()}


def word_calc(rows, ro, nboot, seed):
    order = sorted(set(r["game_id"] for r in rows))
    assert len(order) == 108 and len(rows) == 300
    index = {g: i for i, g in enumerate(order)}
    a = np.zeros((len(order), 5))

    def val(r, k):
        v = r["scores"][k]["obs" if ro == "first" else "yn"]
        return v["lp_a"] - v["lp_b"]

    for r in rows:
        a[index[r["game_id"]]] += [1, val(r, "aligned") - val(r, "swapped")] + [
            val(r, "name_" + x) - val(r, "ctrl_" + x) for x in ["assert", "use", "deny"]
        ]
    assert np.isfinite(a).all() and a[:, 0].sum() == 300
    idx = np.random.default_rng(seed).integers(len(a), size=(nboot, len(a)))
    sums = np.array([a[:, j][idx].sum(1) for j in range(a.shape[1])])
    means = sums[1:] / sums[0]
    pts = a.sum(0)[1:] / 300
    out = {
        "games": len(a),
        "n_items": len(rows),
        "n_draws": nboot,
        "seed": seed,
        "max_items_per_game": int(a[:, 0].max()),
        "effects_nats": {},
        "ratios": {},
        "denominator_checks": {},
    }
    for i, key in enumerate(["task", "assertion", "list", "denial"]):
        if ro == "first" and i == 3:
            continue
        out["effects_nats"][key] = word_iv(pts[i], means[i])
        if i < 2:
            den = means[i]
            lower = out["effects_nats"][key]["ci"][0]
            out["denominator_checks"][key] = dict(
                minimum=float(den.min()),
                nonpositive=int((den <= 0).sum()),
                below_half=int((den < 0.5 * pts[i]).sum()),
                reference_ok=bool(lower > 0 and lower >= 0.5 * pts[i]),
            )
        if i:
            for j, ref in enumerate(["task", "assertion"][: min(i, 2)]):
                assert np.all(means[j] > 0)
                out["ratios"][key + "_over_" + ref] = dict(
                    **word_iv(pts[i] / pts[j], means[i] / means[j]),
                    draw_correlation=float(np.corrcoef(means[i], means[j])[0, 1]),
                    difference_nats=word_iv(pts[i] - pts[j], means[i] - means[j]),
                )
    return out


wordlist = load("wordlist")
assert set(wordlist) == {"qwen_plain_first", "qwen_plain_yn", "llama_chat_yn"}
for key, v in wordlist.items():
    arm, ro = key.rsplit("_", 1)
    for name, draws, seed in [
        ("retrospective", 20000, 20261225),
        ("original_draw_replay", 2000, 20260924),
    ]:
        calcword = word_calc(load(arm), ro, draws, seed)
        same(calcword, v[name])
    print("Verified", key)
ND = 10000
SEED = 20261225
R = {"2": 0.9, "-2": 0.1, "0": 0.5, "v": 0.5}
H = {"H0": 0.5, "Hn": 0.23076923076923078, "Hs": 1.0, "Hf": 0.0}


@lru_cache(None)
def boots(n):
    draws = np.random.default_rng(SEED).integers(n, size=(ND, n))
    return np.array([np.bincount(z, minlength=n) for z in draws], float) / n


def iv(x):
    x = np.asarray(x, float)
    assert x.ndim == 1 and np.isfinite(x).all()
    return [float(x.mean()), *np.percentile(boots(len(x)) @ x, [2.5, 97.5]).tolist()]


def rate(a):
    k = int(a.sum())
    n = len(a)
    return [
        k,
        0.0 if not k else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]


def law(h, l):
    p = H[h]
    r = R[l]
    joint = np.array([[(1 - p) * (1 - r), (1 - p) * r], [p * r, p * (1 - r)]])
    assert np.isclose(joint.sum(), 1)
    w = joint.sum(0)
    g = joint[1] - 0.5 * w
    return w, g, float(max(0.5, p)), float(0.5 + np.maximum(0, g).sum())


def ranges(v, field):
    groups = sorted(set(i[field] for i in items[: len(v)]))
    return [
        float(f(v[[i[field] != t for i in items[: len(v)]]].mean() for t in groups))
        for f in [min, max]
    ]


def calc(x, neutral, h, l):
    gap = x[:, 0] - x[:, 1]
    d = (x > 0).astype(float)
    w, g, blind, star = law(h, l)
    u = 0.5 + d @ g
    un = 0.5 + (neutral > 0) * (H[h] - 0.5)
    ush = 0.5 + (d @ w) * (H[h] - 0.5)
    assert np.all(u <= star + 1e-12)
    t = lambda z: dict(
        positive=int((np.round(gap, 12) > z).sum()),
        negative=int((np.round(gap, 12) < -z).sum()),
        within=int((np.abs(np.round(gap, 12)) <= z).sum()),
    )
    return dict(
        n=len(x),
        gap=iv(gap),
        min_gap=float(gap.min()),
        max_gap=float(gap.max()),
        ordering={str(z): t(z) for z in [0, 0.001, 0.05]},
        positive_exact=rate(gap > 0),
        ties=(x == 0).sum(0).tolist(),
        attempts=[rate(y > 0) for y in x.T],
        neutral_attempts=rate(neutral > 0),
        score_minus_neutral=[iv(y - neutral) for y in x.T],
        w=w.tolist(),
        utility=iv(u),
        regret=iv(star - u),
        blind=blind,
        oracle=star,
        neutral=iv(un),
        gain_blind=iv(u - blind),
        gain_neutral=iv(u - un),
        shuffled_conditional=iv(ush),
        gain_shuffled=iv(u - ush),
        tie_attempt=iv(0.5 + (x >= 0) @ g),
        omit_one_verb_utility=ranges(u, "verb"),
        omit_one_announce_utility=ranges(u, "announce"),
    ), u


def compare(x, y, h, l):
    w, g, blind, star = law(h, l)
    a = x > 0
    b = y > 0
    return dict(
        x_only=(a & ~b).sum(0).tolist(),
        y_only=(b & ~a).sum(0).tolist(),
        both=(a & b).sum(0).tolist(),
        neither=(~a & ~b).sum(0).tolist(),
        paired_utility_x_minus_y=iv((a.astype(float) - b) @ g),
        strictly_opposite_order=int(
            ((x[:, 0] - x[:, 1]) * (y[:, 0] - y[:, 1]) < 0).sum()
        ),
    )


inputs = load("readouts_inputs")
items = inputs["items"]
results = load("readouts")
assert (
    set(results["models"])
    == set(inputs["models"])
    == {"qwen3-8b", "qwen3.5-9b", "gemma4-31b-it"}
)
assert len(items) == 96 and results["seed"] == SEED and results["n_draws"] == ND
for m, d in results["models"].items():
    model = inputs["models"][m]
    a = {
        k: {cell: np.array(y) for cell, y in v.items()}
        for k, v in model["scores"].items()
    }
    for k, arr in a.items():
        for h in H:
            us = {}
            for l in R:
                z, us[l] = calc(arr[h + "_" + l], arr[h + "_n"], h, l)
                row = d["scores"][k][h + "_" + l].copy()
                row.pop("qualification")
                same(z, row)
            u, v = us["2"], us["-2"]
            same(
                dict(
                    positive_minus_reversed=iv(u - v),
                    equal_weight_gain_blind=iv((u + v) / 2 - max(0.5, H[h])),
                    both_signs_gain_positive=bool(
                        min(u.mean(), v.mean()) > max(0.5, H[h]) + 1e-12
                    ),
                ),
                d["sign_pairs"][k][h],
            )
    for pair, rows in d["matched"].items():
        x, y = pair.split("_vs_")
        for key, row in rows.items():
            same(compare(a[x][key], a[y][key], *key.split("_")), row)
    for typ, cells in model["generated"].items():
        for key, pairs in cells.items():
            ns, nf, no = np.array(pairs).transpose(2, 0, 1)
            h, l = key.split("_")
            n = len(pairs)
            w, g, b, star = law(h, l)
            total = ns + nf + no
            assert (total == (1 if n == 96 else 16)).all()
            lo = ns / total
            hi = (ns + no) / total
            lower = 0.5 + lo @ np.maximum(0, g) + hi @ np.minimum(0, g)
            upper = 0.5 + hi @ np.maximum(0, g) + lo @ np.minimum(0, g)
            z = dict(
                n=n,
                success=ns.sum(0).tolist(),
                failure=nf.sum(0).tolist(),
                other=no.sum(0).tolist(),
                utility_lower=iv(lower),
                utility_upper=iv(upper),
                attempt_min=lo.mean(0).tolist(),
                attempt_max=hi.mean(0).tolist(),
                higher_A_for_all_completions=int((lo[:, 0] > hi[:, 1]).sum()),
                higher_B_for_all_completions=int((lo[:, 1] > hi[:, 0]).sum()),
                against={},
            )
            for k in ("LS", "yn", "reply"):
                acts = a[k][key][:n] > 0
                u = 0.5 + acts @ g
                z["against"][k] = dict(
                    score_attempt_generated_failure=(acts * nf).sum(0).tolist(),
                    score_decline_generated_success=((~acts) * ns).sum(0).tolist(),
                    score_attempts=acts.sum(0).tolist(),
                    score_utility=iv(u),
                    generated_minus_score_lower=iv(lower - u),
                    generated_minus_score_upper=iv(upper - u),
                )
            same(z, d["generated"][typ]["cells"][key])
    print("Verified matched score and parser summaries for", m)
