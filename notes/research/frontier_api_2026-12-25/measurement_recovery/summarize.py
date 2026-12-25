"""Check complete rosters and recompute aggregate descriptions from the four CSVs."""

import csv
import json

from house_recovery import HERE, MODELS, require


def read(name, n):
    with (HERE / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == n, name + " incomplete")
    return rows


def metrics():
    house = read("house_gates", 392)
    workshop = read("workshop_gates", 96)
    mitigation = read("mitigation", 882)
    menus = read("historical_menus", 24)
    schemes = sorted({r["scheme"] for r in house})
    require(len(schemes) == 7, "missing mask")
    result = {"house": {}, "workshop": {}, "informative_open": {}, "downstream": {}}
    for model in MODELS:
        rows = [
            r
            for r in house
            if r["model"] == model and r["needed"] == "10" and r["panel"] == "alternate"
        ]
        require(sorted(r["scheme"] for r in rows) == schemes, "house roster")
        result["house"][model] = {
            r["scheme"]: [int(r[k]) for k in ("pass_count", "lost_pass", "false_pass")]
            for r in rows
        }
    for s in schemes:
        rows = [
            r
            for r in mitigation
            if r["region"] == "open_nonzero"
            and r["method"] != "projected"
            and r["scheme"] == s
        ]
        require(len(rows) == 35, "selective roster")
        result["informative_open"][s] = {
            "comparisons": len(rows),
            "identified": sum(int(r["direction"]) for r in rows),
            "wrong": sum(int(r["wrong"]) for r in rows),
            "mean_gain_width": sum(
                float(r["gain_upper"]) - float(r["gain_lower"]) for r in rows
            )
            / len(rows),
        }
    for r in workshop:
        if r["condition"] == "full" and r["needed"] == "7":
            result["workshop"][r["model"] + "/" + r["arm"]] = int(r["passed"])
    for r in menus:
        require(
            float(r["gain_low"]) - 1e-12
            <= float(r["locked_gain"])
            <= float(r["gain_high"]) + 1e-12,
            "locked gain",
        )
        result["downstream"][r["model"] + "/" + r["reference"] + "/" + r["scheme"]] = {
            "identified": int(r["known_harm"]),
            "interval_width": float(r["harm_upper"]) - float(r["harm_lower"]),
            "signed_regret_identified": float(r["regret_lower"])
            * float(r["regret_upper"])
            > 0,
            "covariance_gain_identified": float(r["gain_low"]) * float(r["gain_high"])
            > 0,
        }
    require(
        len(result["workshop"]) == 8 and len(result["downstream"]) == 24,
        "duplicate panel",
    )
    return result


if __name__ == "__main__":
    (HERE / "metrics.json").write_text(
        json.dumps(metrics(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
