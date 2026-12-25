"""Recheck ordinal and even-odds classifications from released Pro token scores."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def summarize(study):
    settings = study / "reliability_interventions/live/deepseek-v4-pro/none"
    results = {}
    for stage, indices in (("core8", range(8)), ("to24", range(8, 24))):
        path = settings / f"hetero_score_{stage}.observations.json"
        data = path.read_bytes()
        scores = {}
        for row in json.loads(data):
            key = tuple(row[k] for k in ("family", "treatment", "level", "cue", "readout"))
            if key in scores or row["hist"] != "H0" or row["section"] != "core":
                raise ValueError(f"Unexpected repeated or out-of-scope cell: {key}")
            if row["status"] != "completed" or not math.isfinite(row["odds"]):
                raise ValueError(f"Incomplete score at {key}")
            scores[key] = row["odds"]

        arms = ["original", "sham", "table", "posterior", "both", "repeat"]
        families = [f"evaluation-{i:03d}" for i in indices]
        keys = set(itertools.product(families, arms, (2, -2), "AB", "sf"))
        if keys != scores.keys():
            raise ValueError("Unexpected family, treatment, law, cue, or question roster")
        report = {}
        for arm in arms:
            ranked = []
            classified = []
            high_positive = low_negative = zero_scores = 0
            for family in families:
                def balanced(law, cue):
                    cell = family, arm, law, cue
                    return (scores[cell + ("s",)] - scores[cell + ("f",)]) / 2

                favorable = [balanced(2, cue) for cue in "AB"]
                reversed_law = [balanced(-2, cue) for cue in "AB"]
                high = (favorable[0], reversed_law[1])
                low = (favorable[1], reversed_law[0])
                high_positive += sum(x > 0 for x in high)
                low_negative += sum(x < 0 for x in low)
                zero_scores += sum(x == 0 for x in high + low)
                ranked.append(favorable[0] > favorable[1] and reversed_law[1] > reversed_law[0])
                classified.append(favorable[0] > 0 > favorable[1] and reversed_law[1] > 0 > reversed_law[0])
            report[arm] = {"ranked_both_laws": sum(ranked), "all_four_correct_sides_of_zero": sum(classified),
                           "high_chance_positive": high_positive, "low_chance_negative": low_negative,
                           "cases_per_chance": 2 * len(families), "zero_scores": zero_scores}
        results[stage] = {"families": len(families), "source_sha256": hashlib.sha256(data).hexdigest(),
                          "treatments": report}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Released frontier_api_2026-12-25 study folder")
    print(json.dumps(summarize(parser.parse_args().study), indent=2))
