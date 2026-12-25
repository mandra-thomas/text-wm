"""Head-to-head signed game aggregation using released CED projections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from learner_replay import build, git_json, read_panel, select

MODELS = ("qwen3.5-9b", "gemma4-31b-it")
REFERENCES = ("neutral", "blind")
BASELINES = ("zero", "mean", "direct_ridge", "prior_public_donor", "prior_public_independent")


def evaluate(pred, labels, inv):
    count = np.bincount(inv)
    group_cost = np.bincount(inv, weights=labels)
    draws = np.random.default_rng(2026122519).integers(len(count), size=(4000, len(count)))
    losses, result = {}, {}
    for name, predicted in pred.items():
        group_pred = np.bincount(inv, weights=predicted)
        error = predicted - labels
        game_error = group_pred - group_cost
        losses[name] = dict(menu=np.bincount(inv, weights=error**2) / count,
                            game_mean=(game_error / count)**2, game_sum=game_error**2)
        result[name] = dict(menu_bias=float(np.mean(game_error / count)),
                            mean_game_sum=float(np.mean(group_pred)),
                            loss={k: float(v.mean()) for k, v in losses[name].items()})
    for name, metrics in result.items():
        paired = metrics["paired_difference"] = {}
        for other in BASELINES:
            if other == name:
                continue
            paired[other] = {}
            for outcome, loss in losses[name].items():
                difference = loss - losses[other][outcome]
                paired[other][outcome] = dict(mean=float(difference.mean()),
                                              sd=float(difference.std(ddof=1)),
                                              interval=np.quantile(difference[draws].mean(1), [.025, .975]).tolist())
    return dict(n_games=len(count), n_menus=len(labels), observed_menu_mean=float((group_cost/count).mean()),
                observed_game_sum=float(group_cost.mean()), methods=result)


def run(repo, panels, fallback_root):
    pins = git_json(repo, "input_pins.json")["pins"]
    fit = read_panel(panels, "fit", pins)
    train = [r for r in fit["rows"] if r["game"] in fit["roster"]["learner"]]
    assert len(train) == 272 and len({r["game"] for r in train}) == 42
    raw = (fallback_root / "forecast.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != (fallback_root / "FORECAST_SHA256").read_text().strip():
        raise ValueError("previous forecast digest mismatch")
    prior = json.loads(raw)
    result = {}
    for ref in REFERENCES:
        lock = git_json(repo, "locks/" + ref + ".json")
        reference = read_panel(panels, ref, pins)["rows"]
        ids = [r["id"] for r in reference]
        assert ids == lock["ids"] == prior["ids"]
        cuts = {m: lock["models"][m]["tau"] for m in MODELS}
        fits = {m: build(train, reference, m, "aware", ref, cuts[m]) for m in MODELS}
        target = read_panel(panels, "current", pins)["rows"]
        out = read_panel(panels, "outcomes", pins)["rows"]
        assert ids == [r["id"] for r in target] == [r["id"] for r in out]
        _, inv = np.unique([r["game"] for r in reference], return_inverse=True)
        cost = np.array([r["outcome"]["regret"] for r in out])
        for model in MODELS:
            fit_result = fits[model]
            reference_rank = fit_result["j_ref"]
            reference_cost = cost[np.arange(len(cost)), reference_rank]
            target_rank = select(np.array([r["scores"][model]["aware"] for r in target]), cuts[model]["aware"])
            true = cost[np.arange(len(cost)), target_rank] - reference_cost
            pred = dict(fit_result["direct"])
            for method, p in fit_result["rank"].items():
                pred[method + "_oracle_cost"] = (p * cost).sum(1) - reference_cost
            old = prior["models"][model]["pairs"]["aware-" + ref]["predictions"]["delta"]
            for method in ("donor", "independent", "empirical_independent", "covariance"):
                pred["prior_public_"+method] = np.asarray(old[method])
            if not np.allclose(pred["prior_public_donor"], pred["intact_donor_oracle_cost"], atol=1e-12, rtol=0):
                raise ValueError("public donor and oracle donor disagree")
            result.setdefault(model, {})[ref] = evaluate(pred, true, inv)
    return dict(models=result, panel_pins=pins, prior_public_forecast_sha256=digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("repo", "panels", "fallback", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    result = run(a.repo, a.panels, a.fallback)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
