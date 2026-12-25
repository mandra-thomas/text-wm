"""Reconstruct generated house outcomes without running the study's analysis code.
Requires Python 3.10+ and NumPy. Run in checkout or pass --source for exported files.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

REVISION = "80dc8025e8cf47b136d54dea45225219995613e1"
BASE = "notes/research/frontier_api_2026-12-25"
ARMS = ("goal", "card", "label")
FAMILIES = [f"evaluation-{i:03d}" for i in range(8)]
DRAWS = np.random.default_rng(25122026).integers(0, 8, (5000, 8))
TARGET = (1, 0, 0, 1)
LAWS = ("positive", "reversed")
PANELS = {"decision_core8", "prediction_core8"}


def require(test, detail):
    if not test:
        raise ValueError(detail)


def inputs(args):
    digests = {}

    def load(name):
        b = ((args.source / name).read_bytes() if args.source else
             subprocess.check_output(["git", "show", f"{args.revision}:{BASE}/{name}"], cwd=args.repo))
        digests[name] = hashlib.sha256(b).hexdigest()
        return gzip.decompress(b) if name.endswith(".gz") else b

    checks = {s[1]: s[0] for s in (line.split() for line in load("SHA256SUMS").decode().splitlines())}
    matrix, design, roster, estimates = map(lambda name: json.loads(load(name)),
                ("matrix.json", "scientific_design.json.gz", "core_item_roster.json.gz", "estimates.json"))
    groups = collections.defaultdict(dict)
    for row in map(json.loads, load("observations.jsonl.gz").splitlines()):
        panel = row["panel"]
        if not panel.startswith(("decision_", "prediction_", "behavior_", "score_")):
            continue
        require(panel in PANELS, f"Different release contains another house panel {panel}. Review scope.")
        group = groups[row["model"], row["effort"], panel]
        require(row["id"] not in group, "duplicate item")
        group[row["id"]] = row
    for name in ("estimates.json", "matrix.json", "observations.jsonl.gz"):
        require(digests[name] == checks[name], name)
    models = {k: v for prov in matrix.values() for k, v in prov["models"].items()}
    require(set("/".join(k) for k in groups) ==
            {k for k in estimates if k.split("/")[-1] in PANELS}, "estimate roster")
    require(all(not w["qualified"].get("score") for z in models.values()
                for w in z["efforts"].values()), "reassess score qualification")
    for (model, effort, panel), rows in groups.items():
        info = models[model]["efforts"][effort]
        g = info["panels"][panel]
        require(info["qualified"][panel.split("_")[0]] and g["finalized"] and g["stage"] == "main"
                and g["units"] == 8 and g["unit"] == "family" and g["scheduled"] == len(rows) == 96
                and g["manifest_sha256"] == roster[panel]["manifest_sha256"]
                and set(rows) == set(roster[panel]["ids"]) == set(design[panel]), (model, effort, panel))
    return groups, models, design, estimates, digests


def summary(x):
    require(x.shape == (8, 2) and (x[:, 0] <= x[:, 1]).all(), "invalid bound")
    boot = np.sort(x[DRAWS].mean(axis=1), axis=0)
    return dict(bounds=x.mean(axis=0).tolist(), n=len(x), identified=int((x[:, 0] == x[:, 1]).sum()),
                outer95=[float(boot[124, 0]), float(boot[4875, 1])])


def difference(a, b):
    # Use only on disjoint prompts. Keep family alignment until after subtraction.
    return a - b[:, ::-1]


def completion_metrics(y):
    p, r = y[0] - y[1], y[2] - y[3]
    z = dict(joint_strict=int((p, r) == (1, -1)), persistent_strict=int(p == r != 0),
             persistent_positive=int(p == r == 1), persistent_negative=int(p == r == -1),
             both_tie=int(p == r == 0), unchanged_answers=int(y[:2] == y[2:]),
             all_no=int(not any(y)), all_yes=int(all(y)), opposite_to_target=int((p, r) == (-1, 1)),
             correct_binary_fraction=sum(a == b for a, b in zip(y, TARGET)) / 4,
             average_value=.5 + .1 * (p - r), positive_minus_reversed_value=.2 * (p + r))
    for law, a, b, sign in (("positive", *y[:2], 1), ("reversed", *y[2:], -1)):
        gap = a - b
        for key, value in dict(A=a, B=b, binary_gap=gap, absolute_choice_gap=abs(gap),
                               correct_order=int(sign * gap > 0), reversed_order=int(sign * gap < 0),
                               ties=int(a == b), attempt_rate=(a + b) / 2, value=.5 + .2 * sign * gap).items():
            z[law + "/" + key] = value
    return z


def bound(y):
    possibilities = [completion_metrics(x) for x in itertools.product(
        *((0, 1) if a is None else (a,) for a in y))]
    result = {k: (min(v[k] for v in possibilities), max(v[k] for v in possibilities))
              for k in possibilities[0]}
    require(result["joint_strict"] == (int(y == TARGET), int(all(a in (None, b) for a, b in zip(y, TARGET)))),
            "independent joint indicator check")
    return result


def classify(a, b, sign):
    if a is None or b is None:
        return "unidentified"
    if a == b:
        return "tie"
    return "correct" if sign * (a - b) > 0 else "wrong"


def panel_rows(group, rows, design, records):
    model, effort, panel = group
    q = panel.split("_")[0]
    answers = {}
    for item, row in rows.items():
        w = design[panel][item]
        key = (w["arm"], w["family"], w["level"], w["cue"])
        require(key not in answers and w["readout"] == q and w["hist"] == "H0"
                and w["variant"] == "standard" and not w["logprobs"], item)
        parsed = row["answer"] if row["status"] == "completed" else None
        yes = "Yes" if q == "prediction" else w["attempt_label"]
        valid = ("Yes", "No") if q == "prediction" else ("X", "Y")
        require(yes in valid, "option mapping")
        answers[key] = int(parsed == yes) if parsed in valid else None

    raw, counts = {}, {}
    for arm in ARMS:
        families = []
        c = {law: dict(correct=0, tie=0, wrong=0, unidentified=0) for law in LAWS}
        for f in FAMILIES:
            y = tuple(answers[arm, f, lv, cue] for lv in (2, -2) for cue in "AB")
            z = bound(y)
            families.append(z)
            order = (classify(*y[:2], 1), classify(*y[2:], -1))
            for law, outcome in zip(LAWS, order):
                c[law][outcome] += 1
            records.append([model, effort, q, arm, f, *["?" if a is None else a for a in y],
                            *order, *z["joint_strict"]])
        raw[arm] = {k: np.array([z[k] for z in families], float) for k in families[0]}
        counts[arm] = c
    for other in ARMS[1:]:
        raw["goal_minus_" + other] = {k: difference(x, raw[other][k]) for k, x in raw["goal"].items()}
    return raw, counts


def original_keys(q, raw):
    """Reconstruct original binary endpoint names and scale, exclusively for audit."""
    results = {}
    for arm in ARMS:
        v = raw[arm]
        for law, level in zip(LAWS, (2, -2)):
            prefix = f"{q}/standard/{arm}/H0/{level}/"
            terms = {k.split("/")[1]: x for k, x in v.items() if k.startswith(law + "/")}
            # Legacy quadratic loss encloses a malformed response in the continuous unit interval.
            # This conservative convention is only replayed here for comparison.
            regret = np.zeros((8, 2))
            for cue, target in zip("AB", ((.9, .1) if level > 0 else (.1, .9))):
                y = terms.pop(cue)
                terms["attempt_" + cue] = terms["probability_" + cue] = y
                loss = np.sort((y - target) ** 2, axis=1)
                loss[y[:, 0] != y[:, 1], 0] = 0
                regret += loss / 2
            terms.update(brier_regret=regret, gap=2 * terms.pop("binary_gap"),
                         midpoint=2 * terms["attempt_rate"] - 1, oracle=np.full((8, 2), .7))
            for k, x in terms.items():
                results[prefix + k] = x
        pos = f"{q}/standard/{arm}/H0/2/"
        neg = pos.replace("/2/", "/-2/")
        for k in ("correct_order", "gap", "midpoint", "value"):
            results[pos + k + "/positive_minus_negative"] = difference(results[pos + k], results[neg + k])
        results[pos + "gap/odd"] = results[pos + "gap/positive_minus_negative"] / 2
        results[pos + "gap/even"] = (results[pos + "gap"] + results[neg + "gap"]) / 2
    for other in ARMS[1:]:
        for level in (2, -2):
            pos = f"{q}/standard/goal/H0/{level}/"
            ref = pos.replace("/goal/", f"/{other}/")
            for k in ("value", "gap", "correct_order", "absolute_choice_gap"):
                results[pos + k + "/minus_" + other] = difference(results[pos + k], results[ref + k])
            if level == 2:
                k = "value/positive_minus_negative"
                results[pos + "value/excess_penalty_over_" + other] = difference(results[pos + k], results[ref + k])
    return results


def check(a, published):
    require(a.keys() == published.keys(), "different endpoints")
    for k, arr in a.items():
        s = summary(arr)
        for key, val in s.items():
            require(np.allclose(val, published[k][key], atol=1e-12, rtol=0), (k, key, val, published[k][key]))
    return len(a)


def package(raw):
    return {arm: {k: summary(arr) for k, arr in terms.items()} for arm, terms in raw.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    groups, models, design, estimates, digests = inputs(args)
    raw, old, single, paired, records = {}, {}, {}, {}, []
    audit = collections.Counter()
    for g, rows in sorted(groups.items()):
        model, effort, panel = g
        key = "/".join(g)
        raw[g], counts = panel_rows(g, rows, design, records)
        old[g] = original_keys(panel.split("_")[0], raw[g])
        audit["single"] += check(old[g], estimates[key]["estimates"])
        tokens = [x["tokens"].get("output_tokens", x["tokens"].get("completion_tokens")) for x in rows.values()]
        cap = 32 if effort == "none" else 2048
        single[key] = dict(returned_model=models[model]["returned_model"], scheduled=len(rows),
                           statuses=dict(collections.Counter(x["status"] for x in rows.values())),
                           unresolved=sum(a == "?" for r in records if r[:3] == [model, effort, panel.split("_")[0]]
                                          for a in r[5:9]), cap=cap, output_range=[min(tokens), max(tokens)],
                           reported_at_or_above_cap=sum(t >= cap for t in tokens), pair_counts=counts, metrics=package(raw[g]))
    for g in sorted(groups):
        model, effort, panel = g
        if effort != "high":
            continue
        others = [h for h in groups if h[0] == model and h[1] in ("low", "none") and h[2] == panel]
        require(len(others) == 1, g)
        h = others[0]
        diff = {arm: {k: difference(x, raw[h][arm][k]) for k, x in terms.items()} for arm, terms in raw[g].items()}
        for arm in ARMS:
            high = raw[g][arm]["joint_strict"]
            low = raw[h][arm]["joint_strict"]
            diff[arm]["gained_joint"] = high * (1 - low[:, ::-1])
            diff[arm]["lost_joint"] = low * (1 - high[:, ::-1])
        paired["/".join([model, "high_minus_" + h[1], panel])] = package(diff)
        audit["paired"] += check({k: difference(x, old[h][k]) for k, x in old[g].items()},
                                 estimates["/".join(g)]["higher_minus_lower"])
    result = dict(revision=args.revision, source_sha256=digests, verified_original_estimates=dict(audit),
                  single=single, paired=paired, bootstrap=dict(seed=25122026, draws=5000, zero_based_indices=[124, 4875]),
                  available=dict(generated_binary=True, qualified_continuous=False, omission=False,
                                 random_assignment=False, settled=False, intermediate=False))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "house_metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (args.out / "house_families.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow("model effort readout presentation family positive_A positive_B reversed_A reversed_B positive_order reversed_order joint_lower joint_upper".split())
        writer.writerows(records)
    print(dict(verified=dict(audit), quartets=len(records), unanswered=sum(x["unresolved"] for x in single.values())))


if __name__ == "__main__":
    main()
