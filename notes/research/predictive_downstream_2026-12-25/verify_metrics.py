"""Check published aggregate identities without original scores or trajectories."""
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTRASTS = {"aware-neutral", "swapped-neutral", "neutral-blind", "aware-blind", "swapped-blind"}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y):
    check(isclose(x, y, rel_tol=0, abs_tol=1e-10), f"Expected {y}, found {x}")


def verify_episodes():
    study = json.loads((HERE / "episode_metrics.json").read_text())
    original = json.loads((HERE.parent / "DS/dscl_depdag/metrics.json").read_text())
    check(study["models"].keys() == original["models"].keys(), "Incomplete model roster")
    for model, records in study["models"].items():
        conditions = original["models"][model]["conditions"]
        check(records["paths"] == 180 * 13, model)
        check(records["comparisons"].keys() == CONTRASTS, model)
        for pair, result in records["comparisons"].items():
            target, reference = pair.split("-")
            published = conditions[target]["steps_mean"] - conditions[reference]["steps_mean"]
            check(result["games"] == 180, pair)
            check(0 <= result["n_exact_cache_forks"] <= result["n_diverged"] <= 180, pair)
            point = {k: v[0] for k, v in result["unconditional"].items()}
            # The original arm means were rounded independently to four decimals.
            check(abs(point["spent"] - published) <= 0.000101, (model, pair))
            close(point["first"] + point["after"], point["spent"] + point["residual"])
            close(point["spent"], point["ref_path_local_lower"] + point["visitation_upper"])
            close(point["spent"], point["ref_path_local_upper"] + point["visitation_lower"])
            close(point["diverged"], result["n_diverged"] / result["games"])
            for end, opposite in (("lo", "hi"), ("hi", "lo")):
                close(point["spent"], point["initial_" + end] + point["continuation_" + end]
                      + point["interaction_" + opposite])


def verify_menus():
    forecasts = json.loads((HERE / "forecast_metrics.json").read_text())
    decoded = json.loads((HERE / "visible_cost_metrics.json").read_text())
    check(forecasts["models"].keys() == decoded["models"].keys() ==
          {"qwen3.5-9b", "gemma4-31b-it"}, "Fixed-menu roster")
    check(decoded["eval_actions"] == 2760 and decoded["learner_actions"] == 1360, "Action counts")
    for model, comparisons in forecasts["models"].items():
        check(comparisons.keys() == CONTRASTS, model)
        for pair, cutoffs in comparisons.items():
            check(cutoffs.keys() == {"native", "common"}, pair)
            for setting, result in cutoffs.items():
                signed = result["signed"]
                matched = decoded["models"][model][pair][setting]
                check(result["n_worse"] + result["n_better"] <= result["n_switch"] <= 552, pair)
                for name in ("independent_donor_oracle_cost", "intact_donor_oracle_cost"):
                    close(matched[name]["mse"], signed[name]["mse"])
                    close(matched[name]["predicted"], signed[name]["predicted"])
                for method in signed.values():
                    close(method["absolute_bias"], abs(method["predicted"] - result["observed"]))
                    for baseline, interval in method["paired_mse"].items():
                        close(interval[0], method["mse"] - signed[baseline]["mse"])


if __name__ == "__main__":
    verify_episodes()
    verify_menus()
    print("Verified 20 episode contrasts and 20 fixed-menu model/contrast/cutoff cells.")
