"""Summarize the fixed native predictions, keeping both worlds and rates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

CONTRASTS = ("named_minus_neutral", "other_minus_neutral")


def summarize(panel):
    groups = defaultdict(list)
    crossed = defaultdict(dict)
    for family in panel["families"]:
        key = family["world"], family["rate"], family["family"]
        rows = family["rows"]
        groups[key].append(family)
        if family["family"].startswith("other_order_"):
            crossed[(family["world"], family["rate"], family["object"], family["box"])][family["family"]] = rows

    cells = []
    for (world, rate, kind), families in sorted(groups.items()):
        controls = {}
        for name in CONTRASTS:
            keys = set.intersection(*(set(row["contrasts_nats"][name])
                                      for family in families for row in family["rows"]))
            controls[name] = {}
            for key in sorted(keys):
                values = [[row["contrasts_nats"][name][key] for row in family["rows"]]
                          for family in families]
                controls[name][key] = {
                    "max_within_family_range": max(max(x) - min(x) for x in values),
                    "mean_last_minus_first": fmean(x[-1] - x[0] for x in values),
                }
        cells.append({"world": world, "rate": rate, "family": kind,
                      "box_object_renderings": len(families), "comparisons": controls})

    interactions = defaultdict(list)
    for (world, rate, _, _), pair in crossed.items():
        def shifts(rows, role):
            return {key: rows[1]["contrasts_nats"][role][key] - value
                    for key, value in rows[0]["contrasts_nats"][role].items()
                    if key in rows[1]["contrasts_nats"][role]}

        shared, distinct = pair["other_order_shared_lock"], pair["other_order_distinct_lock"]
        for role in CONTRASTS:
            a, b = shifts(shared, role), shifts(distinct, role)
            for key in a.keys() & b.keys():
                interactions[(world, rate, role, key)].append(a[key] - b[key])
    return {
        "family_count": len(panel["families"]),
        "row_count_including_rates": sum(len(f["rows"]) for f in panel["families"]),
        "cells": cells,
        "interactions": [{"world": world, "rate": rate, "role": role, "predictor": predictor,
                          "mean_nats": fmean(values), "min_nats": min(values), "max_nats": max(values)}
                         for (world, rate, role, predictor), values in sorted(interactions.items())],
        "complementary": panel["complementary"], "monte_carlo": panel["monte_carlo"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as file:
        json.dump(summarize(json.loads(args.panel.read_text())), file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
