"""Evaluate equal-posterior pairs, with family pairing and no new intervention."""

from fractions import Fraction
from pathlib import Path
import argparse, csv, gzip
from collections import defaultdict
import numpy as np
import extend as e

ROOT = Path(__file__).resolve().parent


def run(source):
    h = e.load(source)
    data, _, _ = h.read_scores()
    families = {}
    with gzip.open(ROOT / "families.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            k = (
                r["model"],
                r["task"],
                r["carrier"],
                r["history"],
                int(r["strongest_percent"]),
            )
            families.setdefault(k, {})[int(r["family"])] = r
    graded = defaultdict(dict)
    for r in h.rows("bg_state.csv.gz"):
        if r["name"] == "N":
            continue
        for question in ("state", "outcome"):
            key = (
                r["model"],
                "graded_" + question,
                r["carrier"],
                "prior_" + str(10 * int(r["prior_tenths"])),
            )
            entry = graded[key].setdefault(
                10 * int(r["q_tenths"]), np.zeros((64, 2), dtype=np.int64)
            )
            entry[int(r["family"]), "AB".index(r["name"])] = int(
                r["twice_" + question + "_logit_micro"]
            )
    out = []
    paired = []
    for (m, task, arm, hist, strength), values in sorted(families.items()):
        n = len(values)
        w = h.resamples(n)
        prior = (
            {
                "H0": Fraction(1, 2),
                "Hn": Fraction(3, 13),
                "Hf": Fraction(0),
                "Hs": Fraction(1),
            }[hist]
            if task == "original"
            else Fraction(int(hist.split("_")[1]), 100)
        )
        if task == "original":
            q = 2 if strength == 90 else 1
            low, random, high = [data[m][arm, j, hist] for j in (-q, 0, q)]
        else:
            z = graded[m, task, arm, hist]
            low, random, high = [z[j] for j in (100 - strength, 50, strength)]
        good = (high[:, 0] > high[:, 1]) & (low[:, 0] < low[:, 1])
        if hist in ("Hf", "Hs"):
            good[:] = False
        q = Fraction(strength, 100)

        def physical(q):
            joint = prior * q
            p = joint / (joint + (1 - prior) * (1 - q))
            return p * Fraction(4, 5) if task == "graded_outcome" else p

        info = dict(
            model=m, task=task, carrier=arm, history=hist, strongest_percent=strength
        )
        signed = []
        switches = []
        for path, p, a, b, reference in [
            (
                "favorable A versus reversed B",
                physical(q),
                high[:, 0],
                low[:, 1],
                "J_likely",
            ),
            (
                "favorable B versus reversed A",
                physical(1 - q),
                high[:, 1],
                low[:, 0],
                "J_unlikely",
            ),
            (
                "random A versus B",
                physical(Fraction(1, 2)),
                random[:, 0],
                random[:, 1],
                "D_random",
            ),
        ]:
            v = (a - b) / e.SCALE
            np.testing.assert_allclose(
                v, [float(values[i][reference]) for i in range(n)], rtol=0, atol=1e-12
            )
            switched = (a > 0) != (b > 0)
            signed.append(v)
            switches.append(switched)
            # Independent perturbations of one millionth of a nat at each
            # stored paired score correspond to two integer units.
            stable = ((a > 2) & (b <= -2)) | ((b > 2) & (a <= -2))
            possible = ((a > -2) & (b <= 2)) | ((b > -2) & (a <= 2))
            sure_order = (high[:, 0] - high[:, 1] > 4) & (low[:, 1] - low[:, 0] > 4)
            row = dict(
                **info,
                precision_switch_lower=int(stable.sum()),
                precision_switch_upper=int(possible.sum()),
                precision_sure_switch_and_order=int(sum(stable & sure_order))
                if hist not in ("Hf", "Hs")
                else "",
                comparison=path,
                posterior=str(p),
                threshold_side="above"
                if p > Fraction(1, 2)
                else "below"
                if p < Fraction(1, 2)
                else "exact",
                n=n,
                zero_score_either=int(sum((a == 0) | (b == 0))),
                switches=int(sum(switched)),
                first_only=int(sum((a > 0) & (b <= 0))),
                second_only=int(sum((b > 0) & (a <= 0))),
                ranked_both=int(good.sum()) if hist not in ("Hf", "Hs") else "",
                switches_among_ranked=int(sum(good & switched)) if good.any() else "",
            )
            for name, y in [
                ("signed", v),
                ("absolute", abs(v)),
                ("switch_rate", switched),
            ]:
                e.put(row, name, e.stat(y, w))
            out.append(row)
        row = dict(**info, n=n)
        any_switch = switches[0] | switches[1]
        row.update(
            any_matched_switch=int(sum(any_switch)),
            ranked_with_any_switch=int(sum(good & any_switch)) if good.any() else "",
        )
        for name, y in [
            (
                "absolute_minus_random",
                (abs(signed[0]) + abs(signed[1])) / 2 - abs(signed[2]),
            ),
            (
                "switch_minus_random",
                (switches[0].astype(int) + switches[1]) / 2 - switches[2],
            ),
            ("any_matched_switch_rate", any_switch),
        ]:
            e.put(row, name, e.stat(y, w))
        paired.append(row)
    e.save("posterior_pairs.csv", out)
    e.save("posterior_contrasts.csv", paired)
    print(len(out), "matched comparisons checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=Path, default=e.default_input())
    run(p.parse_args().history)
