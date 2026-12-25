"""Standalone read-only audit. Run from the project root with the project Python."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

REV = "217ac6eb306670eb0e5d4e8e489c64217c906ca2"
ROOT = "notes/research/ced_craft_2026-12-24/results/"
HERE = Path(__file__).resolve().parent
METHODS = ("aware-blind", "aware-neutral", "neutral-blind", "swapped-blind", "swapped-neutral")
MODELS = ("gemma4-31b-it", "qwen3.5-9b")
OBJECTIVES = ("change selection", "change cost", "reach objective action", "reach objective cost")
ACTION = np.array([(value & -value).bit_length() - 1 if value else 0 for value in range(32)])
WEIGHT = np.array([value.bit_count() for value in range(32)])
CODES = np.arange(32)


def history(name):
    raw = subprocess.check_output(["git", "show", REV + ":" + ROOT + name])
    return json.loads(raw)


def checked_inputs(archive):
    for item in (HERE / "factorial_design.sha256").read_text().splitlines():
        digest, filename = item.split()
        current = sha256((HERE / filename).read_bytes()).hexdigest()
        if filename == "factorial.py" and current != digest:
            assert digest == "3a7d0e5b81fe5dd14bb0b54868292be52861d34c7fb068e0b3215cc2fe7e7822"
            assert current == "4d1bb8e82c2e7a1f8f2cf6ddb021a2b7f54c7b6ac112931f0c730a66c01ba23d"
            original = (HERE / filename).read_bytes().replace(b".get(kind, 0)", b"[kind]")
            assert sha256(original).hexdigest() == digest
            print("Reviewed post-lock source variant:", current)
        else:
            assert current == digest
    pins = history("input_pins.json")["pins"]
    docs = {}
    for role in ("fit", "current", "outcomes"):
        data = (archive / "conditional_execution_2026-12-24/ced_empirical/panels" / role / "panel.json").read_bytes()
        assert sha256(data).hexdigest() == pins[role]
        docs[role] = json.loads(data)
        assert docs[role]["role"] == role and docs[role]["synthetic"] is False
    fit = docs["fit"]
    rows = docs["current"]["rows"]
    game_names = sorted(set(r["game"] for r in rows))
    assert len(rows) == 552 and len(game_names) == 81
    roster = ("\n".join(game_names) + "\n").encode()
    assert sha256(roster).hexdigest() == "b97817f3b585bac7fd4ba6d5f20396a4cb22e3a17f84b8484399402dbf2529f3"
    assert all(int(sha256(("CED-2026-12-22|" + g).encode()).hexdigest()[:8], 16) % 2 == 0 for g in game_names)
    ids = [r["id"] for r in rows]
    labels = {r["id"]: r["outcome"] for r in docs["outcomes"]["rows"]}
    assert len(labels) == len(set(ids)) == len(ids) and set(ids) == set(labels)
    assert len(set(r["game"] for r in fit["rows"])) == 60
    assert not set(r["game"] for r in fit["rows"]).intersection(game_names)
    for r in rows:
        y = labels[r["id"]]
        assert len(set(r["actions"])) == 5
        assert [a + 1 - y["before"] for a in y["after"]] == y["regret"]
        assert all(v == 1 for v, w in zip(y["regret"], y["works"], strict=True) if not w)
    return fit, rows, labels, game_names, pins


def calibrated(fit, model):
    groups = defaultdict(set)
    for r in fit["rows"]:
        groups[r["game"].split("_qual_")[0]].add(r["game"])
    assert len(groups) == 6
    key = lambda game: sha256(("CED-Craft-20261224|" + game).encode()).hexdigest()
    use = {g for group in groups.values() for g in sorted(group, key=key)[:3]}
    assert len(use) == 18 and use == set(fit["roster"]["calibration"])
    cutoffs = {}
    for arm in ("aware", "neutral", "swapped", "blind"):
        values = sorted(
            score for row in fit["rows"] if row["game"] in use
            for score, works in zip(row["scores"][model][arm], row["outcome"]["works"], strict=True)
            if not works
        )
        cutoffs[arm] = values[(9 * len(values) + 9) // 10 - 1]
    return cutoffs


def audit(rows, labels, names, model, contrast, cutoff, mult):
    obj, ref = contrast.split("-")
    group = np.array([names.index(r["game"]) for r in rows])
    gids = np.arange(len(names))[:, None] == group[None, :]
    game_map = gids / gids.sum(axis=1, keepdims=True)

    def estimate(values):
        means = game_map @ values
        draws = (mult @ means) / len(names)
        return {"mean": means.mean().item(), "interval": np.percentile(draws, [2.5, 97.5]).tolist()}

    def values(condition, threshold):
        score = np.array([r["scores"][model][condition] for r in rows])
        return (score > cutoff[threshold]) @ (1 << np.arange(5))

    old, new = values(ref, ref), values(obj, obj)
    masks = np.stack((old, values(obj, ref), values(ref, obj), new))
    prices = np.array([labels[r["id"]]["regret"] for r in rows])
    costs = prices[np.arange(len(rows)), ACTION[masks]]
    base, score, threshold, both = costs
    terms = {
        "score": score - base,
        "threshold": threshold - base,
        "total": both - base,
        "interaction": both + base - threshold - score,
        "symmetric_score": ((score - base) + (both - threshold)) / 2,
        "symmetric_threshold": ((threshold - base) + (both - score)) / 2,
    }
    classes = defaultdict(list)
    pivotal = {key: Counter(selection=0, cost=0) for key in ("reference", "objective")}
    minimum = {key: Counter() for key in OBJECTIVES}
    dual = 0
    for k, (a, b) in enumerate(zip(old, new, strict=True)):
        source, dest = ACTION[a], ACTION[b]
        works = labels[rows[k]["id"]]["works"]
        reverse = a ^ b
        if not a or not b:
            event = {(False, False): "persistent fallback",
                     (False, True): "avoided fallback", (True, False): "newly induced fallback"}[bool(a), bool(b)]
        elif source == dest:
            event = "unchanged accepted action"
        elif source > dest:
            event = "other accepted-action switch" if works[dest] else "infeasible-action inflation"
        else:
            event = "feasible-action suppression" if works[source] else "other accepted-action switch"
        sign = {1: "harm", -1: "rescue", 0: "tie switch" if source != dest else "same action"}[both[k] - base[k]]
        classes[(event, sign)].append(k)
        dual += int(bool(a and b and source != dest and (reverse & 1 << source) and (reverse & 1 << dest)))
        reachable = ((CODES ^ a) & ~reverse) == 0
        for endpoint, initial in (("reference", a), ("objective", b)):
            one_flip = reachable & (WEIGHT[CODES ^ initial] == 1)
            alternatives = ACTION[one_flip]
            pivotal[endpoint]["selection"] += int(np.sum(alternatives != ACTION[initial]))
            pivotal[endpoint]["cost"] += int(np.sum(prices[k, alternatives] != prices[k, ACTION[initial]]))
        possible = (ACTION != source, prices[k, ACTION] != base[k],
                    (ACTION == dest) & (dest != source), (prices[k, ACTION] == both[k]) & (base[k] != both[k]))
        for name, success in zip(OBJECTIVES, possible, strict=True):
            distances = WEIGHT[(CODES ^ a)[reachable & success]]
            if distances.size:
                minimum[name][str(distances.min())] += 1
    mechanism = defaultdict(dict)
    for (category, direction), locations in classes.items():
        contribution = np.zeros(len(rows))
        contribution[locations] = terms["total"][locations]
        mechanism[category][direction] = dict(count=len(locations), games=len(set(group[locations])),
                                               contribution=estimate(contribution))
    raw = [round(estimate(x)["mean"], 7) for x in costs]
    print(model, contrast, "00,10,01,11", raw, "dual", dual)
    return dict(terms={name: estimate(x) for name, x in terms.items()}, mechanisms=mechanism,
                crossings=int(WEIGHT[old ^ new].sum()), both_selected_crossings=dual,
                pivotal=pivotal, minimum_crossing_counts=minimum)


def compare(left, right, at="models"):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), (at, left.keys(), right.keys())
        return sum(compare(value, right[key], at + "/" + key) for key, value in left.items())
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=0, err_msg=at)
    return int(np.size(left))


def main():
    ap = ArgumentParser()
    ap.add_argument("--archive", type=Path, default=Path("../text-wm-runs-archive"))
    ap.add_argument("--metrics", type=Path, default=HERE / "factorial_metrics.json")
    args = ap.parse_args()
    fit, rows, labels, names, pins = checked_inputs(args.archive)
    draws = np.random.Generator(np.random.PCG64(2026122513)).integers(81, size=(4000, 81))
    mult = np.stack([np.bincount(d, minlength=81) for d in draws])
    derived = {}
    for model in MODELS:
        cutoff = calibrated(fit, model)
        derived[model] = {c: audit(rows, labels, names, model, c, cutoff, mult) for c in METHODS}
    check = json.loads(args.metrics.read_bytes())
    assert check["n_games"] == 81 and check["n_menus"] == 552
    assert check["provenance"]["panel_pins"] == pins and check["provenance"]["commit"] == REV
    print("Verified model-specific numeric entries:", compare(derived, check["models"]))


if __name__ == "__main__":
    main()
