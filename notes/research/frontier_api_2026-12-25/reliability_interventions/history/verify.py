"""Exhaustive identities, independent regression check and leakage stress test."""

import argparse, csv, gzip, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import extend as driver

ROOT = Path(__file__).resolve().parent


def table(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(ROOT / name, "rt", newline="") as f:
        yield from csv.DictReader(f)


def verify(source):
    h = driver.load(source)
    cells, neut, meta = h.read_scores()
    # Independently count raw score orders, fixed-posterior pairs and direct payoffs.
    families = 0
    for r in table("families.csv.gz"):
        a, b = float(r["D_positive"]), float(r["D_negative"])
        p, q = float(r["B"]), float(r["R"])
        np.testing.assert_allclose(
            [a, b, min(a, -b), 2 * p],
            [
                p + q,
                p - q,
                float(r["M"]),
                float(r["J_likely"]) - float(r["J_unlikely"]),
            ],
            atol=1e-12,
        )
        if r["strict_both"] != "":
            driver.require(
                int(r["strict_both"]) == int(a > 0 and b < 0), "strict order"
            )
        if r["task"] == "original":
            d = cells[r["model"]]
            i = int(r["family"])
            arm = r["carrier"]
            history = r["history"]
            k = 2 if r["strongest_percent"] == "90" else 1
            x, y = d[arm, -k, history][i]
            driver.require(abs((x - y) / 2e6 - b) < 1e-12, "raw gap")
            if history == "H0":
                val = 0.5 + (0.2 if k == 2 else 0.125) * (int(y > 0) - int(x > 0))
                driver.require(abs(val - float(r["reversed_value"])) < 1e-12, "payoff")
        families += 1
    for r in table("summaries.csv"):
        if r["both_correct"]:
            driver.require(
                sum(
                    int(r[k])
                    for k in [
                        "both_correct",
                        "tied_either",
                        "incorrect_without_tie",
                        "unidentified",
                    ]
                )
                == int(r["n"]),
                "denominator",
            )
    # Reconstruct every held-out regression by expanding its design and solving
    # the penalized least-squares problem with QR/SVD instead of moment equations.
    saved = defaultdict(dict)
    for r in table("predictions.csv.gz"):
        saved[r["model"], r["carrier"], r["target"]][int(r["family"])] = r
    maximum = 0
    rng = np.random.default_rng(311)
    for m, d in cells.items():
        derived = {}
        for arm in ("goal", "label"):
            mild = np.stack([d[arm, i, "H0"] for i in (-1, 0, 1)], axis=1) / 2e6
            derived[arm] = driver.features(mild, neut[m])
        for c in ["goal", "label", "label_minus_goal"]:
            delta = c == "label_minus_goal"
            if delta:
                folds = list(driver.common_folds(meta))
                a, b = derived["goal"]
                a1, b1 = derived["label"]
                X = np.column_stack([a[:, :7], a1[:, 7:] - a[:, 7:], b1 - b])
            else:
                folds = list(h.split(meta, h.ARMS[c]))
                X = np.column_stack(derived[c])
            target = ["joint_rank", "negative_regret", "negative_gap"]
            read = lambda f: np.array(
                [[float(saved[m, c, v][i][f]) for v in target] for i in range(96)]
            )
            y = read("observed")
            published = read("plus_curve")
            counts = np.zeros(96)
            for tr, te in folds:
                counts[te] += 1

                def tokens(idx):
                    return {meta[i][name] for i in idx for name in ["target", "other"]}

                driver.require(not (tokens(tr) & tokens(te)), "noun leak")
                for key in ["verb", "label_noun"] if delta else [h.ARMS[c]]:
                    driver.require(
                        not ({meta[i][key] for i in tr} & {meta[i][key] for i in te}),
                        "wording leak",
                    )
                center = X[tr].mean(0)
                spread = X[tr].std(0)
                Z = (X - center) / np.where(spread > 1e-10, spread, 1)
                sol = np.linalg.lstsq(
                    np.vstack([Z[tr], np.eye(Z.shape[1]) * np.sqrt(0.2 * len(tr))]),
                    np.vstack([y[tr] - y[tr].mean(0), np.zeros((Z.shape[1], 3))]),
                    rcond=None,
                )[0]
                pred = Z[te] @ sol + y[tr].mean(0)
                pred[:, :2] = np.clip(
                    pred[:, :2], [-1, -0.4] if delta else [0, 0], [1, 0.4]
                )
                maximum = max(maximum, float(abs(pred - published[te]).max()))
                # Poison all test labels, require predictions to remain identical.
                bogus = y.copy()
                bogus[te] = rng.normal(size=bogus[te].shape) * 10000
                predict = lambda y0: driver.ridge(tr, te, y0, X, np.ones((1, 96)))
                np.testing.assert_array_equal(predict(y), predict(bogus))
            np.testing.assert_array_equal(counts, 1)
    driver.require(maximum < 1e-10, "independent estimates")
    print(
        "Verified",
        families,
        "family rows and",
        sum(map(len, saved.values())),
        "held-out forecasts. Maximum least-squares difference",
        maximum,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=Path, default=driver.default_input())
    verify(p.parse_args().history)
