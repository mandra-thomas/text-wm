"""Rebuild the matched panel with only the needed coarse source classes."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

import panel
from score_inputs import make_probes
from summarize import summarize
from wf.research.theory_ae import coarse_mix

ROOT = Path(__file__).resolve().parent


def required_classes():
    # Relabeling boxes and swapping objects leave coarse classes invariant.
    return sorted({coarse_mix.classes(task, events, ("take", 0, 1))[1]
                   for task in (0, 1, 2)
                   for events in panel.family_events(0, 1).values()})


def compute_coarse():
    classes = required_classes()
    for world in panel.WORLDS:
        for key in classes:
            table = coarse_mix.enumerate_c1((world, key))
            masses = coarse_mix.c1_sums({"c2": table})[key]
            yield {"world": world, "relation": key[0], "events": key[1], "masses": masses.tolist()}


def load_coarse():
    result = {world: {} for world in panel.WORLDS}
    for row in json.loads((ROOT / "coarse_classes.json").read_text()):
        key = row["relation"], tuple(tuple(e) for e in row["events"])
        result[row["world"]][key] = np.array(row["masses"])
    for table in result.values():
        if set(table) != set(required_classes()):
            raise ValueError("Incomplete coarse class inventory")
    return result


def check(actual, expected, path="root"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different fields at {path}")
        for name, value in expected.items():
            check(actual[name], value, f"{path}.{name}")
    elif isinstance(expected, (list, tuple)):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            check(a, b, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, atol=2e-12, rtol=2e-12):
            raise ValueError(f"Numerical mismatch at {path}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Mismatch at {path}: {actual} vs {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-coarse", action="store_true", help="Also enumerate all used coarse classes")
    args = parser.parse_args()
    coarse = load_coarse()
    if args.verify_coarse:
        for row in compute_coarse():
            key = row["relation"], row["events"]
            np.testing.assert_allclose(row["masses"], coarse[row["world"]][key], atol=0, rtol=1e-10)
        print("Coarse class enumeration verified", flush=True)
    families = [
        panel.make_family(world, obj, box, name, events, rate, coarse)
        for world, obj, box, rate in itertools.product(panel.WORLDS, (0, 1), range(1, 7), panel.RATES)
        for name, events in panel.family_events(obj, box).items()
    ]
    results = {"families": families, "complementary": panel.complementary(),
               "monte_carlo": panel.validate_simulation()}
    with gzip.open(ROOT / "matched_predictions.json.gz", "rt") as stream:
        check(results, json.load(stream))
    check(summarize(results), json.loads((ROOT / "metrics.json").read_text()))
    with gzip.open(ROOT / "native_inputs.jsonl.gz", "rt") as stream:
        check(list(make_probes(results)), [json.loads(line) for line in stream])
    print("Verified full predictions, Monte Carlo checks, summary and scoring inputs")


if __name__ == "__main__":
    main()
