"""Exact released-panel score/threshold attribution and crossing replay."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ced_components import release


def choose(passes):
    return next((i for i, accepted in enumerate(passes) if accepted), 0)


def diagnose(old, new, works, costs):
    before, after = choose(old), choose(new)
    fallback_before, fallback_after = not any(old), not any(new)
    if fallback_before and fallback_after:
        label = "persistent fallback"
    elif fallback_after:
        label = "newly induced fallback"
    elif fallback_before:
        label = "avoided fallback"
    elif after < before and not works[after]:
        label = "infeasible-action inflation"
    elif after > before and works[before]:
        label = "feasible-action suppression"
    elif after != before:
        label = "other accepted-action switch"
    else:
        label = "unchanged accepted action"

    upward = not old[after] and new[after]
    downward = old[before] and not new[before]
    changed = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    minimum = {}
    pivotal = {}
    for name, endpoint in (("reference", old), ("objective", new)):
        picked = choose(endpoint)
        pivotal[name] = Counter()
        for i in changed:
            trial = list(endpoint)
            trial[i] = not trial[i]
            alternative = choose(trial)
            pivotal[name]["selection"] += picked != alternative
            pivotal[name]["cost"] += costs[picked] != costs[alternative]
    for n in range(1, len(changed) + 1):
        for subset in combinations(changed, n):
            trial = list(old)
            for i in subset:
                trial[i] = new[i]
            choice = choose(trial)
            if choice != before:
                minimum.setdefault("change selection", n)
            if costs[choice] != costs[before]:
                minimum.setdefault("change cost", n)
            if before != after and choice == after:
                minimum.setdefault("reach objective action", n)
            if costs[before] != costs[after] and costs[choice] == costs[after]:
                minimum.setdefault("reach objective cost", n)
    return label, before, after, upward and downward, changed, pivotal, minimum


def replay(row, model, target, reference, tau):
    scores = row["scores"][model]
    costs = row["cost"]
    passes = {(u, v): [x > tau[v] for x in scores[u]]
              for u in (reference, target) for v in (reference, target)}
    base = costs[choose(passes[reference, reference])]
    score = costs[choose(passes[target, reference])] - base
    threshold = costs[choose(passes[reference, target])] - base
    total = costs[choose(passes[target, target])] - base
    interaction = total - score - threshold
    label, before, after, both, crossed, pivotal, minimum = diagnose(
        passes[reference, reference], passes[target, target], row["works"], costs)
    assert costs[after] - costs[before] == total
    sign = "harm" if total > 0 else "rescue" if total < 0 else "tie switch" if before != after else "same action"
    return {
        "term": dict(score=score, threshold=threshold, interaction=interaction, total=total,
                     symmetric_score=score + interaction / 2,
                     symmetric_threshold=threshold + interaction / 2),
        "label": label, "sign": sign, "both_selected_crossings": both,
        "crossings": len(crossed), "pivotal": {k: dict(v) for k, v in pivotal.items()},
        "minimum": minimum,
    }


def summarize(rows, results):
    games, inv, size = np.unique([r["game"] for r in rows], return_inverse=True, return_counts=True)
    samples = np.random.default_rng(2026122513).integers(len(games), size=(4000, len(games)))

    def average(values):
        values = np.asarray(values, float)
        means = np.bincount(inv, weights=values) / size
        interval = np.quantile(means[samples].mean(axis=1), [.025, .975])
        return dict(mean=float(means.mean()), interval=interval.tolist())

    terms = {term: average([item["term"][term] for item in results])
             for term in results[0]["term"]}
    labels = {}
    for label in sorted({r["label"] for r in results}):
        labels[label] = {}
        for sign in ("harm", "rescue", "tie switch", "same action"):
            mask = np.array([r["label"] == label and r["sign"] == sign for r in results])
            if mask.any():
                labels[label][sign] = dict(
                    count=int(mask.sum()), games=len(set(inv[mask])),
                    contribution=average(mask * [r["term"]["total"] for r in results]))
    assert np.isclose(sum(cell["contribution"]["mean"] for labels_by_sign in labels.values()
                          for cell in labels_by_sign.values()), terms["total"]["mean"])
    minimum = {k: dict(sorted(Counter(r["minimum"][k] for r in results if k in r["minimum"]).items()))
               for k in ("change selection", "change cost", "reach objective action", "reach objective cost")}
    return dict(terms=terms, mechanisms=labels,
                crossings=sum(r["crossings"] for r in results),
                both_selected_crossings=sum(r["both_selected_crossings"] for r in results),
                pivotal={end: {kind: sum(r["pivotal"][end].get(kind, 0) for r in results) for kind in ("selection", "cost")}
                         for end in ("reference", "objective")},
                minimum_crossing_counts=minimum)


def run(repo, panels):
    rows, _, published, provenance = release(repo, panels)
    # release() verified this exact document before adding its cost labels.
    outcome_raw = (panels / "outcomes" / "panel.json").read_bytes()
    from ced_components import sha
    if sha(outcome_raw) != provenance["panel_pins"]["outcomes"]:
        raise ValueError("outcome digest changed")
    for row, label in zip(rows, json.loads(outcome_raw)["rows"], strict=True):
        if row["id"] != label["id"]:
            raise ValueError("outcome row mismatch")
        row["works"] = label["outcome"]["works"]
    models = {}
    for model, orig in published["models"].items():
        models[model] = {}
        for key, metrics in orig["prediction"].items():
            target, reference = key.split("-")
            results = [replay(r, model, target, reference, orig["tau"]) for r in rows]
            summary = summarize(rows, results)
            target_mean = metrics["cost"]["observed"]["estimate"]
            if not np.isclose(summary["terms"]["total"]["mean"], target_mean, atol=1e-12, rtol=0):
                raise ValueError(f"published mean mismatch for {model} {key}")
            models[model][key] = summary
    return dict(provenance=provenance, n_menus=len(rows), n_games=len({r["game"] for r in rows}), models=models)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    options = p.parse_args()
    with options.output.open("x") as f:
        json.dump(run(options.repo, options.panels), f, indent=2, allow_nan=False)
        f.write("\n")
