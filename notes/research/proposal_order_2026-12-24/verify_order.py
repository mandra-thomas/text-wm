"""Independent scalar audit for the primary fixed-menu order comparison.

Run --self-test without research data. For released results pass --release,
--previous, --run and the separately recorded --forecast-sha256.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent
FREEZE = "fca4203b09ecaa12a2e01450501bfade21a2b5147e6e426564eaa1d20c8615f7"
PARENT = "dc4cd8f39de51f5e95cc89c6d84affdc56e43421db397b2dcc89c4305cc7c9b4"
ROSTER = "b97817f3b585bac7fd4ba6d5f20396a4cb22e3a17f84b8484399402dbf2529f3"
MODELS = ("qwen3.5-9b", "gemma4-31b-it")
ORDERS = tuple(permutations(range(5)))
POLICIES = ("native", "uniform")
GAUSSIANS = ("independent", "covariance")
PAIR = "aware-blind"
KEYS = ("a1_ref", "a1_target", "a3_ref", "a3_target", "penalty_a1", "penalty_a3",
        "gamma", "f_target", "new_harm", "rescue", "worsen", "gross_worse",
        "gross_better", "policy_tie", "policy_same", "f_reference", "new_fallback")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, where):
    check(isclose(actual, expected, abs_tol=1e-12, rel_tol=0),
          f"{where}, scalar {actual!r}, recorded {expected!r}")


def verified(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, f"digest mismatch {path}")
    return raw


def select(scores, cutoff, order):
    for candidate in order:
        if scores[candidate] > cutoff:
            return candidate, candidate, False
    winner = order[0]
    for candidate in order[1:]:
        if scores[candidate] > scores[winner]:
            winner = candidate
    return order[0], winner, True


def menu(ref, target, cut_ref, cut_target, cost):
    check(all(len(v) == 5 for v in (ref, target, cost)), "menu width")
    f0, f1 = max(ref) <= cut_ref, max(target) <= cut_target
    totals = dict.fromkeys(KEYS, 0)
    for i, order in enumerate(ORDERS):
        a, b, before = select(ref, cut_ref, order)
        c, d, after = select(target, cut_target, order)
        check((before, after) == (f0, f1), "fallback changed under permutation")
        penalty1 = cost[c] - cost[a]
        penalty3 = cost[d] - cost[b]
        delta = penalty1 - penalty3
        check(delta == after * (cost[order[0]] - cost[d]) - before * (cost[order[0]] - cost[b]),
              "within-order intervention identity")
        record = dict(a1_ref=cost[a], a1_target=cost[c], a3_ref=cost[b], a3_target=cost[d],
                      penalty_a1=penalty1, penalty_a3=penalty3, gamma=delta, f_target=after,
                      new_harm=after and not before and cost[c] > cost[a],
                      rescue=after and cost[c] > cost[d], worsen=after and cost[c] < cost[d],
                      gross_worse=penalty1 > 0, gross_better=penalty1 < 0,
                      policy_tie=c != d and cost[c] == cost[d], policy_same=after and c == d,
                      f_reference=before, new_fallback=after and not before)
        if i == 0:
            native = record
        for key, value in record.items():
            totals[key] += value
    uniform = {key: total / 120 for key, total in totals.items()}
    tie_term = 0
    for line, scores, cutoff, sign in (("ref", ref, cut_ref, 1), ("target", target, cut_target, -1)):
        eligible = [cost[j] for j, value in enumerate(scores) if value > cutoff]
        winners = [cost[j] for j, value in enumerate(scores) if value == max(scores)]
        close(uniform["a1_" + line], fmean(eligible or cost), "uniform first choice")
        close(uniform["a3_" + line], fmean(eligible or winners), "uniform best-score fallback")
        if not eligible:
            tie_term += sign * (cost[scores.index(max(scores))] - fmean(winners))
    psi = native["gamma"] - uniform["gamma"]
    close(psi, (f1 - f0) * (cost[0] - fmean(cost)) + tie_term, "tie-corrected order interaction")
    return {"native": native, "uniform": uniform, "psi": psi, "harm": native["new_harm"]}


def cutoff_check(fit, model, cuts):
    groups = defaultdict(set)
    for row in fit["rows"]:
        g = row["game"]
        groups[g.split("_qual_")[0]].add(g)
    check(len(groups) == 6 and all(len(v) == 10 for v in groups.values()), "development groups")
    selected = set()
    for names in groups.values():
        def key(game):
            return sha256(("CED-Craft-20261224|" + game).encode()).digest(), game
        selected.update(sorted(names, key=key)[:3])
    check(sorted(selected) == fit["roster"]["calibration"], "calibration roster")
    for arm in ("blind", "aware"):
        values = sorted(score for row in fit["rows"] if row["game"] in selected
                        for score, works in zip(row["scores"][model][arm], row["outcome"]["works"], strict=True)
                        if not works)
        limit = len(values) // 10
        threshold = values[-limit-1] if limit else values[-1] + 1e-6
        check(threshold == cuts[arm], f"{model} {arm} calibration")


def verify_model(model, panels, lock, metrics, per_game, previous):
    cuts = lock["cuts"][model]
    cutoff_check(panels["fit"], model, cuts)
    check(cuts == previous["models"][model]["tau"]["10"], "parent cutoff")
    games, outcomes = [], []
    for row, label in zip(panels["current"]["rows"], panels["outcomes"]["rows"], strict=True):
        source = label["outcome"]
        cost = [1 + successor - source["before"] for successor in source["after"]]
        check(cost == source["regret"] and set(cost) <= {0, 1}, "regret")
        scores = row["scores"][model]
        games.append(row["game"])
        outcomes.append(menu(scores["blind"], scores["aware"], cuts["blind"], cuts["aware"], cost))

    def compare(suffix, values, published):
        stats = per_game["metrics"][f"{model}/{PAIR}/{suffix}"]
        buckets = defaultdict(list)
        for game, value in zip(games, values, strict=True):
            buckets[game].append(value)
        for game, n, total in zip(per_game["games"], stats["n"], stats["sum"], strict=True):
            check(n == len(buckets[game]), suffix + " denominator")
            close(fsum(buckets[game]), total, suffix + " sum")
        result = fmean(fmean(v) for v in buckets.values())
        check(published["observations"] == 552 and published["games"] == 81, suffix)
        close(result, published["estimate"], suffix)
        return result

    report = metrics["models"][model][PAIR]
    estimates = lock["models"][model][PAIR]
    committed = lock["forecast_summary"][model][PAIR]
    summary = {}
    for rule in POLICIES:
        summary[rule] = {}
        for j, key in enumerate(KEYS):
            y = [m[rule][key] for m in outcomes]
            value = compare("obs/" + rule + "/" + key, y, report["observed"][rule][key])
            if j < 9:
                summary[rule][key] = value
            for arm in GAUSSIANS:
                p = [row[POLICIES.index(rule)][j] for row in estimates["policies"][arm]]
                value = compare(f"policy/{arm}/{rule}/{key}", p, report["forecast_policy"][arm][rule][key])
                close(value, committed["policies"][arm][rule][key]["estimate"], "policy lock")
                if j < 7:
                    loss = [(pred - obs)**2 for pred, obs in zip(p, y, strict=True)]
                    score = report["policy_loss"][rule + "/" + key][arm]["mse"]
                    compare(f"pl/{rule}/{key}/mse/{arm}", loss, score)
    for key, field in (("f_target", "target_fallback_count"), ("f_reference", "reference_fallback_count"),
                       ("new_harm", "native_harm_count")):
        check(sum(m["native"][key] for m in outcomes) == report[field], field)
    summary["psi"] = compare("obs/psi", [m["psi"] for m in outcomes], report["psi"])
    for arm in GAUSSIANS:
        for i, probabilities in enumerate(estimates["distributions"][arm]):
            check(len(probabilities) == 64 and probabilities[0] == probabilities[32] == 0 and
                  all(isfinite(x) and x >= 0 for x in probabilities), "state mass")
            close(fsum(probabilities), 1., "total probability")
            fallback = fsum(probabilities[33:])
            close(fallback, previous["models"][model]["pairs"][PAIR]["predictions"]["f1"][arm][i],
                  "parent rejection probability")
            for rule in estimates["policies"][arm][i]:
                close(fallback, rule[7], "forecast rejection changed with order")
    for key in ("psi", "harm"):
        y = [m[key] for m in outcomes]
        summary[key + "_loss"] = {}
        for arm in GAUSSIANS:
            p = estimates["estimates"][arm][key]
            for i, values in enumerate(estimates["policies"][arm]):
                close(p[i], values[0][8] if key == "harm" else values[0][6] - values[1][6], "policy price")
            if key == "harm":
                check(all(0 <= v <= 1 for v in p), "harm probabilities")
            loss = [(pred - obs)**2 for pred, obs in zip(p, y, strict=True)]
            recorded = report[key + "_loss"][arm]
            mean = compare(f"loss/{key}/pred/{arm}", p, recorded["mean"])
            close(mean, committed["prediction"][arm][key]["estimate"], key + " forecast lock")
            summary[key + "_loss"][arm] = compare(f"loss/{key}/mse/{arm}", loss, recorded["mse"])
        scores = summary[key + "_loss"]
        close(scores["independent"] - scores["covariance"], report[key + "_gains"]["independent"]["estimate"],
              key + " paired gain")
    return summary


def self_test():
    check(len(set(ORDERS)) == 120, "permutations")
    costs = [1, 0, 1, 1, 0]
    result = menu([0, 1, 0, 0, 0], [-1, 0, 0, -1, -1], 0, 0, costs)
    check(result["native"]["new_harm"] and result["native"]["gamma"] == 1, "strict cutoff")
    close(result["uniform"]["a3_target"], .5, "equal maxima")
    close(result["uniform"]["new_harm"], .6, "new fallback risk")
    close(result["psi"], .9, "interaction")
    reverse = menu([-1, 0, 0, -1, -1], [0, 1, 0, 0, 0], 0, 0, costs)
    close(reverse["psi"], -.9, "reversed interaction")
    for scores in ([1] * 5, [0] * 5, [-1, 0, 0, 0, 0]):
        fixed = menu(scores, scores, 0, 0, costs)
        check(fixed["psi"] == 0 and not fixed["harm"], "unchanged policy")
    print("Independent synthetic tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--forecast-sha256")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.release, args.previous, args.run, args.forecast_sha256)):
        parser.error("Provide the released run, previous forecast, CED release and external forecast digest.")
    analysis = args.run / "analysis"
    hashes = {}
    for file in ("metrics.json", "per_game.json"):
        hashes[file] = sha256((analysis / file).read_bytes()).hexdigest()
    metrics = json.loads(verified(analysis / "metrics.json", hashes["metrics.json"]))
    per_game = json.loads(verified(analysis / "per_game.json", hashes["per_game.json"]))
    for line in verified(BASE / "freeze.sha256", FREEZE).decode().splitlines():
        digest, name = line.split(maxsplit=1)
        verified(BASE / name, digest)
    check(args.forecast_sha256 == (args.run / "FORECAST_SHA256").read_text().strip()
          == metrics["lock_sha256"], "forecast receipt")
    lock = json.loads(verified(args.run / "forecast.json", args.forecast_sha256))
    previous = json.loads(verified(args.previous, PARENT))
    check(lock["freeze"] == metrics["code_sha256"] == FREEZE and lock["parent_lock"] == PARENT, "frozen code")
    pins = json.loads((BASE / "input_pins.json").read_bytes())["pins"]
    check(pins == metrics["inputs"] and lock["pins"] == {k: pins[k] for k in ("blind", "neutral", "fit")},
          "release pins")
    panels = {}
    for key, digest in pins.items():
        data = verified(args.release / "panels" / key / "panel.json", digest)
        if key in ("current", "outcomes", "fit"):
            panels[key] = json.loads(data)
            check(panels[key]["role"] == key and not panels[key]["synthetic"], "panel role")
    rows = panels["current"]["rows"]
    games = sorted({r["game"] for r in rows})
    check(games == per_game["games"] and len(games) == 81 and
          sha256(("\n".join(games) + "\n").encode()).hexdigest() == ROSTER, "game roster")
    check(len(set(lock["ids"])) == len(lock["ids"]) == 552 and
          [r["id"] for r in rows] == [r["id"] for r in panels["outcomes"]["rows"]]
          == lock["ids"] == previous["ids"], "menu roster")
    results = {model: verify_model(model, panels, lock, metrics, per_game, previous) for model in MODELS}
    print(json.dumps(dict(verified=True, comparison=PAIR, forecast=args.forecast_sha256,
                          analysis_sha256=hashes, models=results), indent=2))


if __name__ == "__main__":
    main()
