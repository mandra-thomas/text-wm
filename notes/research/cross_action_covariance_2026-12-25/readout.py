"""Print the locked analysis endpoints without printing identifiers."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("metrics", type=Path)
args = p.parse_args()
d = json.loads(args.metrics.read_text())

def estimate(record):
    return record["estimate"]

for model, pairs in d["models"].items():
    for pair, r in pairs.items():
        out = dict(model=model, pair=pair)
        for name in ("worse", "better", "switch", "equal_cost_switch"):
            v = r["counts"][name]
            out[name] = [v["menus"], v["games"], estimate(v["average"])]
        out["observed_delta"] = estimate(r["counts"]["cost"]["average"])
        out["harm_briers"] = {k: estimate(v["brier"]) for k,v in r["losses"]["worse"].items()}
        out["choice_briers"] = {k: estimate(v["choice_brier"]) for k,v in r["geometry"].items()}
        out["switch_briers"] = {k: estimate(v["switch_brier"]) for k,v in r["geometry"].items()}
        out["harm_gains"] = r["gains"]["worse"]
        out["rival"] = r["rival"]
        out["choice_gain"], out["switch_gain"] = (r["gains"][k] for k in ("choice", "switch"))
        out["variance_gain"] = r["margin_variance"]["gain"]
        if pair == "aware-blind":
            out["numeric"] = r["diagnostics"]["forecast_numerics"]
            out["refits"] = r["refit_harm_gains"]
            out["dev_precision"] = r["diagnostics"]["projected_precision"]
            out["benefit_briers"] = {k: estimate(v["brier"]) for k,v in r["losses"]["better"].items()}
            out["signed_mse_mae"] = {k: [estimate(v[t]) for t in ("mse","mae")] for k,v in r["losses"]["cost"].items()}
        print(json.dumps(out))
print(json.dumps(d["qwen_minus_gemma"]))
