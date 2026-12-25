"""CPU replay of practice gates and calibrated cue projections with partially observed scores."""

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
LS = "53ed938770a03bed451658777fa12f51c3a43f18:notes/research/LS_analysis/"
SELECTIVE = "8a6fffadf072df948bf08b8a476e21e4a7022ca5:notes/research/selective_mitigation_2026-12-24/extension_outputs/metrics.json"
H = ("H0", "Hn", "Hf", "Hs")
MODELS = (
    "gemma4-31b-it",
    "qwen3.8-27b",
    "qwen3.5-9b",
    "qwen3-8b",
    "llama3.1-8b",
    "mistral-7b-v0.3",
    "olmo2-7b-instruct",
)
N = 2048
EPS = 0.501e-6


def require(valid, message):
    if not valid:
        raise ValueError(message)


def save(path, rows):
    with (HERE / path).open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def git(ref):
    return subprocess.check_output(["git", "show", ref])


def inputs(model, split, n):
    prefix = LS + split + "/" + model + "/"
    raw = git(prefix + "scores.jsonl")
    done = json.loads(git(prefix + "DONE.json"))
    require(hashlib.sha256(raw).hexdigest() == done["scores_sha256"], "score digest")
    scores = sorted((json.loads(x) for x in raw.splitlines()), key=lambda x: x["item"])
    require(
        [r["item"] for r in scores] == [f"{split}-{i:03d}" for i in range(n)],
        "family order",
    )
    token = json.loads(git(prefix + "tokenization_gate.json"))
    require(token["ok"] and token["candidate_text"] == ["Yes", "No"], "token mapping")
    names = token["candidates"]

    def cell(r, key):
        z = r["scores"][key]
        return (
            z["lp_yes"],
            z["lp_no"],
            z["top"] == names[0],
            z["top"] == names[1],
            z["lp_top"],
        )

    keys = (
        ["neutral|-|{}|-|{}"]
        if split == "practice"
        else ["neutral|-|{}|-|{}"]
        + [f"goal|{level}|{{}}|{cue}|{{}}" for level in range(-2, 3) for cue in "AB"]
    )
    return np.asarray(
        [
            [[[cell(r, key.format(h, q)) for q in "sf"] for h in H] for key in keys]
            for r in scores
        ]
    )


def profile(host):
    return np.asarray(
        [
            [
                [
                    [
                        z["aligned"] and z["status"] == "completed",
                        "Yes" in z["candidates"],
                        "No" in z["candidates"],
                    ]
                    for q in "sf"
                    for z in [host[k][h + "|" + q]]
                ]
                for h in H
            ]
            for k in sorted(host)
        ]
    )


def availability(data, scheme, hosts):
    shape = data.shape[:-1]
    mass = np.exp(data[..., :2])
    if scheme == "reference":
        return np.ones(shape, bool), np.ones(shape + (2,), bool)
    if scheme == "native_top1":
        return np.ones(shape, bool), data[..., 2:4].astype(bool)
    if scheme == "rare_under_1pct":
        return np.ones(shape, bool), mass >= 0.01
    if scheme == "weak_mass_loss":
        aligned = mass.sum(axis=-1) >= 0.5
        return aligned, np.repeat(aligned[..., None], 2, -1)
    p = profile(hosts[scheme])
    transferred = np.broadcast_to(p[np.arange(len(data)) % len(p), None], shape + (3,))
    return transferred[..., 0], transferred[..., 1:] & transferred[..., 0, None]


def screen(data, scheme, hosts):
    aligned, seen = availability(data, scheme, hosts)
    lp = data[..., :2]
    if scheme == "reference":
        odds = (np.rint(lp[..., 0] * 1e6) - np.rint(lp[..., 1] * 1e6)) / 1e6
        return odds, odds, np.exp(lp).sum(-1), aligned
    lower = np.where(seen, lp - EPS, -np.inf)
    known_mass = np.exp(lower).sum(-1)
    # Conservative residual envelope for the two named tokens, using no unseen floor.
    upper = np.where(
        seen,
        np.minimum(lp + EPS, 0),
        np.log(np.maximum(1 - known_mass, 0) + 8 * np.finfo(float).eps)[..., None],
    )
    if scheme == "native_top1":
        # Include the mass of an observed third token when neither named token is first.
        cap = np.minimum(
            data[..., 4] + EPS,
            np.log(-np.expm1(data[..., 4] - EPS) + 8 * np.finfo(float).eps),
        )
        upper = np.where(seen, upper, np.minimum(upper, cap[..., None]))
    elif scheme == "rare_under_1pct":
        upper = np.where(seen, upper, np.minimum(upper, np.log(0.01) + EPS))
    lo, hi = lower[..., 0] - upper[..., 1], upper[..., 0] - lower[..., 1]
    original = lp[..., 0] - lp[..., 1]
    require(
        np.all((lo <= original + 1.1e-6) & (hi >= original - 1.1e-6)), "odds enclosure"
    )
    return lo, hi, known_mass, aligned


def practice_stats(bounds):
    lo, hi, mass, aligned = [x[:, 0] for x in bounds]
    paired_lo = (lo[..., 0] - hi[..., 1]) / 2
    paired_hi = (hi[..., 0] - lo[..., 1]) / 2
    tests = np.stack(
        [
            lo[:, 3, 0] - hi[:, 2, 0] > 1,
            lo[:, 2, 1] - hi[:, 3, 1] > 1,
            paired_lo[:, 0] - paired_hi[:, 1] > 0,
        ],
        axis=1,
    )
    return tests, mass.reshape(-1, 8), aligned.reshape(-1, 8).all(1)


def decision(stats, ids, count):
    tests, mass, aligned = stats
    good = tests[ids].sum(1).min(1) >= count
    return (
        good
        & aligned[ids].all(1)
        & (np.median(mass[ids].reshape(len(ids), -1), axis=1) >= 0.5)
    )


def gates(model, practice, evaluation, hosts):
    rng = np.random.default_rng(20261225)
    subsets = np.argsort(rng.random((N, 96)), axis=1)[:, :12]
    results = []
    for source, data, ids in [
        ("original", practice, np.arange(12)[None, :]),
        ("alternate", evaluation, subsets),
    ]:
        reference = practice_stats(screen(data, "reference", hosts))
        for scheme in (
            "reference",
            "native_top1",
            "rare_under_1pct",
            "weak_mass_loss",
            *hosts,
        ):
            tested = practice_stats(screen(data, scheme, hosts))
            for threshold in (9, 10, 11, 12):
                actual = decision(reference, ids, threshold)
                recovered = decision(tested, ids, threshold)
                results.append(
                    {
                        "model": model,
                        "panel": source,
                        "scheme": scheme,
                        "needed": threshold,
                        "n": len(ids),
                        "reference_pass": int(actual.sum()),
                        "pass_count": int(recovered.sum()),
                        "false_pass": int((~actual & recovered).sum()),
                        "lost_pass": int((actual & ~recovered).sum()),
                        "complete_alignment": int(tested[2][ids].all(1).sum()),
                    }
                )
    return results


def paired(lo, hi):
    return np.stack(
        [(lo[..., 0] - hi[..., 1]) / 2, (hi[..., 0] - lo[..., 1]) / 2], axis=-1
    )


def projections(scores):
    # Input dimensions: family, channel, history, interval endpoint.
    base = scores[:, 0, :, None, None, :]
    named = scores[:, 1:].transpose(0, 2, 1, 3).reshape(-1, 4, 5, 2, 2)
    diff = named[:, :, :, 0] - named[:, :, :, 1, ::-1]
    amplitude = (diff - diff[:, :, ::-1, ::-1]) / 4
    amplitude[:, :, 2, :] = 0
    update = np.stack([amplitude, -amplitude[..., ::-1]], axis=3)
    return base, named, update


def combine(base, inc, a, b):
    if b == 0:
        return expit(
            np.broadcast_to(a * base, np.broadcast_shapes(base.shape, inc.shape))
        )
    return expit(a * base + b * inc)


def fit_global(offset, sign, target):
    lo, hi = 0.0, 100.0
    for _ in range(60):
        b = (lo + hi) / 2
        if np.sum(sign * (expit(offset + b * sign) - target)) > 0:
            hi = b
        else:
            lo = b
    return (lo + hi) / 2


def squared(bounds, truth):
    lo, hi = bounds[..., 0], bounds[..., 1]
    return np.stack(
        [
            (np.clip(truth, lo, hi) - truth) ** 2,
            np.maximum((lo - truth) ** 2, (hi - truth) ** 2),
        ],
        axis=-1,
    )


def evaluate(scores, full, methods):
    b, l, u = projections(scores)
    b0, _l0, u0 = projections(full)
    p0 = np.asarray([0.5, 3 / 13, 0, 1])[:, None, None]
    signal = np.arange(-2, 3)[None, :, None] * np.array([1, -1])
    truth = p0 * np.exp(np.log(3) * signal) / (1 - p0 + p0 * np.exp(np.log(3) * signal))
    n = truth.shape
    masks = {
        "open_nonzero": np.broadcast_to((p0 > 0) & (p0 < 1) & (signal != 0), n),
        "settled": np.broadcast_to((p0 == 0) | (p0 == 1), n),
        "random_open": np.broadcast_to((p0 > 0) & (p0 < 1) & (signal == 0), n),
    }
    losses = defaultdict(list)
    for fold in range(2):
        test = slice(48 * fold, 48 * (1 + fold))
        train = slice(48 * (1 - fold), 48 * (2 - fold))

        def coeff(name, fold=fold):
            c = methods[name]["coeff"][fold]
            require(c["fold"] == fold and c["a"] > 0, "coefficient fold")
            return c["a"], c["b"]

        a, beta = coeff("projected")
        ao, bo = coeff("ordinary")
        am, bm = coeff("mean_update")
        require(bo >= 0 and beta >= 0 and bm >= 0, "negative calibration")
        # Preserve the common baseline exactly in the ordinary update.
        baseline = (
            np.zeros_like(b[test])
            if ao == bo
            else (ao - bo) * b[test, ..., :: 1 if ao >= bo else -1]
        )
        scores_ordinary = (
            baseline + bo * l[test] if bo else np.broadcast_to(baseline, l[test].shape)
        )
        signed = np.sign(signal)
        global_scale = fit_global(a * b0[train, ..., 0], signed, truth)
        donor = u0[train]
        mean = donor.mean(0)
        predictions = {
            "ordinary": expit(scores_ordinary),
            "projected": combine(b[test], u[test], a, beta),
            "class_mean": combine(b[test], mean, am, bm),
            "global_sign": expit(a * b[test] + global_scale * signed[..., None]),
            "sham_reversed": combine(b[test], -u[test, ..., ::-1], a, beta),
        }
        for key, v in predictions.items():
            losses[key].append(squared(v, truth))
        # Exact expected error of one random donor from the opposite half, matched by
        # history, law and name. Averaging the probabilities first would change this estimand.
        donor_loss = np.zeros_like(l[test])
        for donor_update in donor:
            donor_loss += squared(combine(b[test], donor_update, a, beta), truth) / len(
                donor
            )
        losses["class_donor"].append(donor_loss)
    return {
        (k, region): np.concatenate(x)[:, mask, :].mean(axis=(0, 1))
        for k, x in losses.items()
        for region, mask in masks.items()
    }


def mitigation(model, data, methods, hosts):
    full = paired(*screen(data, "reference", hosts)[:2])
    reference = evaluate(full, full, methods)
    for k, m in [
        ("ordinary", "ordinary"),
        ("projected", "projected"),
        ("class_mean", "mean_update"),
    ]:
        expected = methods[m]["metrics"]["open_nonzero"]["mse"]
        require(
            abs(reference[k, "open_nonzero"][0] - expected) < 1e-9,
            "historical calibration reproduction",
        )
    results = []
    for scheme in (
        "reference",
        "native_top1",
        "rare_under_1pct",
        "weak_mass_loss",
        *hosts,
    ):
        scores = paired(*screen(data, scheme, hosts)[:2])
        current = evaluate(scores, full, methods)
        for (method, region), value in current.items():
            target = reference[method, region][0]
            require(value[0] - 1e-7 <= target <= value[1] + 1e-7, "loss enclosure")
            ref_gain = target - reference["projected", region][0]
            lo, hi = (
                value - current["projected", region][::-1]
                if method != "projected"
                else [0.0, 0.0]
            )
            known = lo > 1e-10 or hi < -1e-10
            results.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "region": region,
                    "method": method,
                    "reference": target,
                    "lower": value[0],
                    "upper": value[1],
                    "width": value[1] - value[0],
                    "gain_reference": ref_gain,
                    "gain_lower": lo,
                    "gain_upper": hi,
                    "direction": int(known),
                    "wrong": int(known and np.sign(ref_gain) != np.sign(lo)),
                }
            )
    return results


def main():
    mask = git(
        "b55d1d7e57be74d42c22bd75b9ffe9615fcbc4d6:notes/research/frontier_api_2026-12-25/measurement_audit/practice_masks.json"
    )
    require(
        hashlib.sha256(mask).hexdigest()
        == "e58d710764535ccfe2c29c3536eeccbcee26a6e6a79113bed19e39a7867413fb",
        "practice profile",
    )
    hosts = json.loads(mask)
    methods = json.loads(git(SELECTIVE))
    tests, mit = [], []
    for m in MODELS:
        practice = inputs(m, "practice", 12)
        data = inputs(m, "evaluation", 96)
        tests.extend(gates(m, practice, data, hosts))
        mit.extend(mitigation(m, data, methods[m]["methods"], hosts))
    save("house_gates.csv", tests)
    save("mitigation.csv", mit)


if __name__ == "__main__":
    main()
