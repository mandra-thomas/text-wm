"""Game-held-out advancement screen restricted to the CED learner projection."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from learner_replay import build, game_weights, git_json, read_panel, score_arrays, select

REFERENCES = ("neutral", "blind")
BASE = ("zero", "mean", "margin_only", "direct_ridge")
CANDIDATES = {
    "estimated_cost": ("event_decomposition", "combined_rank_visible_cost"),
    "oracle_cost": ("combined_rank_oracle_cost",),
}
DONORS = ("intact_donor_oracle_cost", "independent_donor_oracle_cost")


def partition(rows):
    strata = defaultdict(set)
    history = defaultdict(set)
    for row in rows:
        game = row["game"]
        strata[tuple(game.split("_")[1:3])].add(game)
        history[row["history_sha"]].add(game)
    if any(len(games) > 1 for games in history.values()):
        raise ValueError("visible histories overlap between distinct learner games")
    folds = {}
    for names in strata.values():
        games = sorted(names, key=lambda game: sha256(("paperA-dev-v1|" + game).encode()).hexdigest())
        for i, game in enumerate(games):
            folds[game] = i % 4
    if len(folds) != 42:
        raise ValueError("incomplete learner roster")
    return folds


def evaluate(rows, folds, model, ref, cuts):
    costs, predictions, games = [], defaultdict(list), []
    for f in range(4):
        train = [r for r in rows if folds[r["game"]] != f]
        test = [r for r in rows if folds[r["game"]] == f]
        forecast = build(train, test, model, "aware", ref, cuts)
        target = select(score_arrays(test, model, "aware"), cuts["aware"])
        cost = np.array([r["outcome"]["regret"] for r in test])
        current = cost[np.arange(len(cost)), forecast["j_ref"]]
        costs.extend(cost[np.arange(len(cost)), target] - current)
        games.extend(r["game"] for r in test)
        for name in (*BASE, *CANDIDATES["estimated_cost"]):
            predictions[name].extend(forecast["direct"][name])
        for method in ("combined_rank", "intact_donor", "independent_donor"):
            predictions[method + "_oracle_cost"].extend((forecast["rank"][method] * cost).sum(1) - current)
    values = np.asarray(costs)
    names = np.array(games)
    weight = game_weights(names)
    loss = {name: float(np.average((np.asarray(pred)-values)**2, weights=weight))
            for name, pred in predictions.items()}
    support = dict(harm_games=len(set(names[values > 0])), rescue_games=len(set(names[values < 0])))
    schemes = {}
    for regime, options in CANDIDATES.items():
        baselines = (*BASE, *DONORS) if regime == "oracle_cost" else BASE
        best = min(baselines, key=lambda m: (loss[m], m))
        schemes[regime] = dict(comparator=best, candidates={
            method: dict(advance=loss[method] < loss[best] and min(support.values()) >= 20,
                         loss_difference=loss[method]-loss[best]) for method in options})
    return dict(loss=loss, support=support, regimes=schemes)


def main(repo, panels):
    pins = git_json(repo, "input_pins.json")["pins"]
    fit = read_panel(panels, "fit", pins)
    train = [r for r in fit["rows"] if r["game"] in fit["roster"]["learner"]]
    folds = partition(train)
    model_names = set(train[0]["scores"])
    # The releases contain fixed calibration cutoffs, never evaluation outcomes here.
    tau = git_json(repo, "locks/blind.json")["models"]
    result = {model: {ref: evaluate(train, folds, model, ref, tau[model]["tau"])
                      for ref in REFERENCES} for model in sorted(model_names)}
    return dict(fit_digest=pins["fit"], menus=len(train), games=len(folds), folds=4, models=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("repo", "panels", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = main(a.repo, a.panels)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
