"""Descriptive paired comparisons and a figure from already scored game summaries."""
import argparse
import json
from pathlib import Path

import numpy as np


def supplement(per_game):
    games = len(per_game["games"])
    table = per_game["metrics"]
    draws = np.random.Generator(np.random.PCG64(2026122404)).integers(games, size=(4000, games))

    def g(key):
        q = table[key]
        return np.asarray(q["sum"])/q["n"]

    def stats(v):
        return dict(estimate=float(np.mean(v)), interval=np.quantile(v[draws].mean(1), [.025, .975]).tolist())

    out = {}
    for model in ("qwen3.5-9b", "gemma4-31b-it"):
        base = model+"/aware-blind"
        out[model] = dict(
            fallback_risk_mse_gain=stats(g(base+"/loss/psi/mse/covariance")-
                                         g(base+"/loss/psi/mse/fallback_risk")),
            uniform_cost_change={key: stats(g(base+"/obs/uniform/"+key)-g(base+"/obs/native/"+key))
                                 for key in ("a1_ref", "a1_target", "a3_ref", "a3_target")},
            prerequisite_cost_change={key: stats(g(base+"/obs/prerequisite/"+key)-g(base+"/obs/native/"+key))
                                      for key in ("a1_ref", "a1_target", "a3_ref", "a3_target")},
        )
    return out


def figure(metrics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = metrics["models"]["qwen3.5-9b"]["aware-blind"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    colors = ("#254975", "#ab5029")
    labels = ("Native", "Uniform", "Prerequisite-first")
    for j, (name, label) in enumerate(zip(("native", "uniform", "prerequisite"), labels, strict=True)):
        ob = q["observed"][name]
        offset = .14
        for k, tag in enumerate(("a1_ref", "a1_target")):
            rec = ob[tag]
            mu = rec["estimate"]
            lo, hi = rec["interval"]
            axes[0].errorbar(mu, j+(-offset if k == 0 else offset), xerr=[[mu-lo], [hi-mu]],
                             marker="o", color=colors[k], capsize=3,
                             label=("Omission", "Actual objective")[k] if j == 0 else None)
    axes[0].set_yticks(range(3), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Local regret per menu")
    axes[0].set_title("First proposal used when all reject")
    axes[0].legend(frameon=False, loc="lower right")
    records = [q["psi"], q["psi_loss"]["independent"]["mean"],
               q["psi_loss"]["covariance"]["mean"], q["psi_loss"]["fallback_risk"]["mean"]]
    names = ("Observed", "Independence", "Covariance", "Rejection-risk control")
    axes[1].axvline(0, color="#8b8b8b", linewidth=1, linestyle="--")
    for j, r in enumerate(records):
        mu = r["estimate"]
        lo, hi = r["interval"]
        axes[1].errorbar(mu, j, xerr=[[mu-lo], [hi-mu]], marker="o",
                         color=colors[int(j>0)], capsize=3)
    axes[1].set_yticks(range(4), names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Order × fallback effect per menu")
    axes[1].set_title("Native minus uniform")
    for ax in axes:
        ax.grid(axis="x", alpha=.22)
    fig.suptitle("Qwen3.5-9B on CED-Craft · Actual objective versus omission", fontsize=12)
    fig.savefig(path, dpi=170)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis", type=Path)
    args = ap.parse_args()
    base = args.analysis
    result = supplement(json.loads((base/"per_game.json").read_text()))
    with (base/"descriptive_supplement.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write(chr(10))
    figure(json.loads((base/"metrics.json").read_text()), base/"order_effects.png")


if __name__ == "__main__":
    main()
