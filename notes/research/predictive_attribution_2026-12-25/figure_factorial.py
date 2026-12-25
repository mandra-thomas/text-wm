"""Plot signed fixed-menu effects on native axes for each model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


def plot(metrics, stem):
    models = metrics["models"]
    comparisons = [("aware-neutral", "True task vs neutral"),
                   ("aware-blind", "True task vs omission")]
    terms = [("score", "Score change"), ("threshold", "Cutoff change"),
             ("interaction", "Interaction"), ("total", "Combined")]
    colors = ("#2166AC", "#B35806", "#762A83", "#202527")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True, layout="constrained")
    for ax, (model, name) in zip(axes, [("qwen3.5-9b", "Qwen3.5-9B"),
                                       ("gemma4-31b-it", "Gemma-4-31B-it")], strict=True):
        ax.set_title(name, loc="left", fontweight="bold", pad=7)
        ax.axvline(0, color="#687176", lw=.8, zorder=0)
        ax.axhline(3.7, color="#D6DADC", lw=.7, zorder=0)
        for group, (contrast, _) in enumerate(comparisons):
            for j, ((key, _), color) in enumerate(zip(terms, colors, strict=True)):
                v = models[model][contrast]["terms"][key]
                x, (low, high) = 100*v["mean"], 100*np.asarray(v["interval"])
                ax.errorbar(x, group*4.5+j, xerr=np.array([[x-low], [high-x]]),
                            fmt="D" if j == 3 else "o", ms=4, capsize=2, lw=1.1, c=color)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.grid(axis="x", color="#EDDFDF", lw=.45)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(8.05, -.55)
    ys = [i*4.5+j for i in range(2) for j in range(4)]
    axes[0].set_yticks(ys, [
        (comparison+"\n" if j == 0 else "") + name
        for _, comparison in comparisons for j, (_, name) in enumerate(terms)
    ])
    fig.supxlabel("Extra optimal interactions per 100 menus", fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("stem", type=Path)
    a = p.parse_args()
    plot(json.loads(a.metrics.read_text()), a.stem)
