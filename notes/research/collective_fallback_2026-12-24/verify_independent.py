"""Run only after both the forecast receipt and the evaluator's output exist.

Usage: python3 verify_independent.py --release /path/to/ced_empirical --run run-v1
The optional --forecast-sha256 lets a second custodian supply an external receipt.
Uses only the Python standard library. No project modules are loaded.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

SUITE = Path(__file__).resolve().parent
FREEZE = "e6a62d4032f6fff3f053f8328ee59c986b23d9bb107f15bd8df973cd215f781f"
ROSTER = "b97817f3b585bac7fd4ba6d5f20396a4cb22e3a17f84b8484399402dbf2529f3"
PARENT = {
    "blind": "786d124a456b70745ffd98672d924f126b63b4a11e34e7e38f819fe92d30ac79",
    "neutral": "b749dac053e9ba4b6172b602f440be69c2cc7bfcd292a0871654f02a36cb7e80",
}
MODELS = ("qwen3.5-9b", "gemma4-31b-it")
PAIR = "aware-blind"


def check(condition, where):
    if not condition:
        raise ValueError("verification failed at " + str(where))


def close(actual, expected, where):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
          f"{where}, scalar {actual!r}, recorded {expected!r}")


def read_checked(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, path)
    return raw


def manifest(path, pin=None):
    raw = read_checked(path, pin) if pin else path.read_bytes()
    seen = set()
    for line in raw.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        target = (path.parent / name.removeprefix("*")).resolve()
        check(target.is_relative_to(path.parent.resolve()) and target not in seen, name)
        seen.add(target)
        read_checked(target, digest)
    check(seen, path)
    return len(seen)


def calibration(fit, model):
    groups = defaultdict(set)
    for row in fit["rows"]:
        game = row["game"]
        groups[game.split("_qual_")[0]].add(game)
    check(len(groups) == 6 and all(len(x) == 10 for x in groups.values()), "strata")
    selected = set()
    for names in groups.values():
        ordered = sorted(names, key=lambda g: (sha256(("CED-Craft-20261224|" + g).encode()).digest(), g))
        selected.update(ordered[:3])
    check(sorted(selected) == fit["roster"]["calibration"], "calibration roster")
    thresholds = {}
    for arm in ("blind", "aware"):
        failed = sorted(
            score for row in fit["rows"] if row["game"] in selected
            for score, works in zip(row["scores"][model][arm], row["outcome"]["works"], strict=True)
            if not works
        )
        allowed = len(failed) // 10
        thresholds[arm] = failed[-1-allowed] if allowed else failed[-1] + 1e-6
    return thresholds


def decisions(scores, cut):
    check(len(scores) == 5 and all(math.isfinite(x) for x in scores), "scores")
    first = None
    best = 0
    for j, score in enumerate(scores):
        if score > cut and first is None:
            first = j
        if score > scores[best]:
            best = j
    if first is None:
        return True, 0, best, best
    return False, first, first, best


def replay(row, outcome, model, tau):
    cost = [1 + after - outcome["before"] for after in outcome["after"]]
    check(cost == outcome["regret"] and len(cost) == 5 and set(cost) <= {0, 1}, row["id"])
    scores = row["scores"][model]
    f0, a0, b0, k0 = decisions(scores["blind"], tau["blind"])
    f1, a1, b1, k1 = decisions(scores["aware"], tau["aware"])
    d0, d1 = cost[a0] - cost[b0], cost[a1] - cost[b1]
    check(d0 == f0 * (cost[0] - cost[k0]) and d1 == f1 * (cost[0] - cost[k1]), "D")
    delta = cost[a1] - cost[a0]
    gamma = delta - (cost[b1] - cost[b0])
    check(gamma == d1 - d0, "Gamma")
    harm = f1 and not f0 and cost[a1] > cost[a0]
    opportunity = not f0 and a0 != 0
    check(not harm or opportunity, "harm opportunity")
    return dict(f0=f0, f1=f1, harm=harm, opportunity=opportunity, new=f1 and not f0,
                persistent=f1 and f0, avoided=f0 and not f1, neither=not f0 and not f1,
                ca0=cost[a0], ca1=cost[a1], cb0=cost[b0], cb1=cost[b1],
                ck0=cost[k0], ck1=cost[k1], d0=d0, d1=d1, gamma=gamma,
                rescue0=d0 > 0, rescue1=d1 > 0, delta=delta)


def verify_model(model, fit, current, outcomes, lock, metrics, per_game):
    expected = metrics["models"][model][PAIR]
    source = lock["models"][model]
    tau = calibration(fit, model)
    for arm, cutoff in tau.items():
        check(cutoff == source["tau"]["10"][arm] == expected["thresholds"]["10"][arm], arm)
    truth = [replay(row, label["outcome"], model, tau)
             for row, label in zip(current, outcomes, strict=True)]
    games = [row["game"] for row in current]
    checks = {}

    def compare(name, values, record, eligible=None):
        by_game = {g: [] for g in per_game["games"]}
        for i, value in enumerate(values):
            if eligible is None or eligible[i]:
                by_game[games[i]].append(value)
        stats = per_game["metrics"][f"{model}/{PAIR}/{name}"]
        check(len(stats["sum"]) == len(stats["n"]) == 81, name)
        for j, rows in enumerate(by_game.values()):
            check(stats["n"][j] == len(rows), name)
            close(math.fsum(rows), stats["sum"][j], name)
        means = [fmean(rows) for rows in by_game.values() if rows]
        check(len(means) == record["games"] and
              sum(map(len, by_game.values())) == record["observations"], name)
        result = fmean(means)
        close(result, record["estimate"], name)
        return result

    for field in truth[0]:
        values = [r[field] for r in truth]
        obs = expected["observed_10"][field]
        value = compare("replay10/" + field, values, obs)
        if type(values[0]) is bool:
            check(sum(values) == obs["count"] and
                  len({g for g, y in zip(games, values) if y}) == obs["event_games"], field)
        if field in {"f1", "harm", "d0", "d1", "gamma", "delta"}:
            checks[field] = dict(mean=value, positive=sum(y > 0 for y in values),
                                 negative=sum(y < 0 for y in values), total=sum(values))

    pair = source["pairs"][PAIR]
    opportunities = [r["opportunity"] for r in truth]
    for event in ("f1", "harm"):
        forecasts = pair["predictions"][event]
        for suffix, mask in (("", None), ("_opportunity", opportunities)):
            name = event + suffix
            result = expected[name]
            check(set(forecasts) == set(result["forecasts"]), name)
            losses = {}
            for arm, predictions in forecasts.items():
                check(len(predictions) == 552 and all(-1e-12 <= x <= 1 + 1e-12 for x in predictions), arm)
                errors = [(min(1., max(0., p)) - y[event]) ** 2
                          for p, y in zip(predictions, truth, strict=True)]
                losses[arm] = compare(name + "/brier/" + arm, errors,
                                      result["forecasts"][arm]["loss"], mask)
            if "independent" in losses and "covariance" in losses:
                gain = losses["independent"] - losses["covariance"]
                close(gain, result["gains"]["independent"]["estimate"], name + " gain")
                checks[name + "_brier"] = dict(independent=losses["independent"],
                                               covariance=losses["covariance"], gain=gain)
            else:
                support = pair["fits"]["harm_cost"]
                check(event == "harm" and support["status"] == "insufficient games"
                      and support["games"] < 5 and "independent" not in result["gains"]
                      and "covariance" not in losses and "independent" not in losses, name)
                checks[name + "_brier"] = dict(unavailable=support)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--forecast-sha256")
    args = parser.parse_args()
    run = args.run.resolve()
    analysis = run / "analysis"
    check(all((analysis / f).is_file() for f in ("metrics.json", "per_game.json")), "evaluation incomplete")
    receipt = (run / "FORECAST_SHA256").read_text().strip()
    if args.forecast_sha256:
        check(receipt == args.forecast_sha256, "external forecast receipt")
    checked = {"freeze": manifest(SUITE / "freeze.sha256", FREEZE)}
    lock = json.loads(read_checked(run / "forecast.json", receipt))
    metrics = json.loads((analysis / "metrics.json").read_bytes())
    per_game = json.loads((analysis / "per_game.json").read_bytes())
    check(lock["code_sha256"] == metrics["code_sha256"] == FREEZE, "protocol")
    check(metrics["forecast_sha256"] == receipt, "evaluation receipt")
    pins = json.loads((SUITE / "input_pins.json").read_bytes())["pins"]
    check(metrics["input_pins"] == pins and metrics["parent_locks"] == PARENT, "parent receipts")
    check(lock["pins"] == {k: pins[k] for k in ("fit", "blind", "neutral")}, "predictor release")
    for folder in (run, analysis):
        file = folder / "SHA256SUMS"
        if file.exists():
            checked[str(file.relative_to(run))] = manifest(file)
    for name, digest in PARENT.items():
        read_checked(args.release / "locks" / (name + ".json"), digest)
    panels = {}
    for name, digest in pins.items():
        raw = read_checked(args.release / "panels" / name / "panel.json", digest)
        if name in ("current", "outcomes", "fit"):
            panel = json.loads(raw)
            check(panel["role"] == name and panel["synthetic"] is False, name)
            panels[name] = panel
    rows, labels = panels["current"]["rows"], panels["outcomes"]["rows"]
    ids = [r["id"] for r in rows]
    check(len(ids) == len(set(ids)) == 552 and ids == lock["ids"] == [r["id"] for r in labels], "menu order")
    games = sorted({r["game"] for r in rows})
    check(len(games) == 81 and games == per_game["games"] and
          sha256(("\n".join(games) + "\n").encode()).hexdigest() == ROSTER, "evaluation roster")
    check(all(int(sha256(("CED-2026-12-22|" + g).encode()).hexdigest()[:8], 16) % 2 == 0 for g in games),
          "reserved game")
    check(set(lock["models"]) == set(metrics["models"]) == set(MODELS), "models")
    results = {m: verify_model(m, panels["fit"], rows, labels, lock, metrics, per_game) for m in MODELS}
    print(json.dumps(dict(verified=True, forecast_sha256=receipt, manifests=checked,
                          panels=len(pins), parent_locks=len(PARENT), models=results), indent=2))


if __name__ == "__main__":
    main()
