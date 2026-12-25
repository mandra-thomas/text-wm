"""Format the preregistered endpoints and descriptive contrasts."""
import json
from pathlib import Path
import sys

source = Path(sys.argv[1])
data = json.loads(source.read_text())


def f(x, signed=False):
    if x is None:
        return "—"
    return f"{x:+.6f}" if signed else f"{x:.6f}"


def iv(x):
    return "unavailable" if x is None else "[" + ", ".join(f(n, True) for n in x) + "]"


def est(x):
    return x["estimate"]


def metric(values, method, endpoint="brier"):
    return values.get(method, {}).get(endpoint, {}).get("estimate")


def method_name(method):
    return {"mean": "learner prevalence", "structure": "reference margins and structure",
            "donor_shifts": "mean shift", "donor_geometry": "intact donor shifts"}.get(method, "unavailable")


print("| Model | Harmful menus / games | Independent harm Brier | Covariance harm Brier | Gain, simultaneous 97.5% interval | Learner-selected existing comparator |")
print("|---|---:|---:|---:|---|---|")
for model, pairs in data["models"].items():
    r = pairs["aware-blind"]
    harm = r["counts"]["worse"]
    l = r["losses"]["worse"]
    g = r["gains"]["worse"]["matched"]
    method = r["rival"]["selected"]
    cells = [model, f'{harm["menus"]} / {harm["games"]}', f(metric(l,"independent")), f(metric(l,"covariance")),
             f(est(g), True) + " " + iv(g["simultaneous_interval"]),
             method_name(method) + " " + f(metric(l, "ced_"+str(method)))]
    print("| " + " | ".join(cells) + " |")


print("\n| Model | Choice Brier, independent / covariance | Switch Brier, independent / covariance | Benefit Brier, independent / covariance | Signed cost MSE, independent / covariance | Signed cost MAE, independent / covariance |")
print("|---|---:|---:|---:|---:|---:|")
for model, pairs in data["models"].items():
    r = pairs["aware-blind"]
    cells = [model]
    for target in ("choice_brier", "switch_brier"):
        cells.append(" / ".join(f(est(r["geometry"][k][target])) for k in ("independent", "covariance")))
    for target, loss in (("better", "brier"), ("cost","mse"), ("cost","mae")):
        cells.append(" / ".join(f(metric(r["losses"][target], k, loss)) for k in ("independent", "covariance")))
    print("| " + " | ".join(cells) + " |")


print("\n| Target, Qwen minus Gemma | Observed | Independent | Covariance | Swapped correlations | Absolute gap error reduction with covariance, 95% interval |")
print("|---|---:|---:|---:|---:|---|")
gap = data["qwen_minus_gemma"]
for name, label in (("worse","Harm probability"),("better","Benefit probability"),("cost","Signed regret")):
    r = gap[name]
    reduction = r.get("absolute_error_reduction", {})
    cells = [label, *(f(r.get(k,{}).get("estimate"),True) for k in ("observed","independent","covariance","swap")),
             f(reduction.get("estimate"),True) + " " + iv(reduction.get("interval"))]
    print("| " + " | ".join(cells) + " |")


print("\n| Model and displayed line versus reference | Harm menus / games | Matched harm Brier gain, pointwise 95% interval |")
print("|---|---:|---|")
names = {"aware":"actual task", "swapped":"different task", "neutral":"neutral exploration","blind":"omission"}
for model,pairs in data["models"].items():
    for key,r in pairs.items():
        if key == "aware-blind":
            continue
        a,b = [names[x] for x in key.split("-")]
        h = r["counts"]["worse"]
        gain = r["gains"]["worse"].get("matched",{})
        cells = [f"{model}, {a} versus {b}",f'{h["menus"]} / {h["games"]}',
                 f(gain.get("estimate"), True) + " " + iv(gain.get("interval"))]
        print("| " + " | ".join(cells) + " |")
