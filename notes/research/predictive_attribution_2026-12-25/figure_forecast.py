"""Comparative predictive loss on the released CED-Craft menus."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

LABELS = {
    "direct_ridge": "Direct ridge",
    "combined_rank_visible_cost": "Learned rank + estimated cost",
    "prior_public_donor": "Intact shifts + public cost",
    "prior_public_independent": "Independent shifts + public cost",
}


def main(metrics, stem):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.0), layout="constrained")
    for ax, (model, name) in zip(axes, [("qwen3.5-9b", "Qwen3.5-9B"),
                                       ("gemma4-31b-it", "Gemma-4-31B-it")], strict=True):
        ax.set_title(name, loc="left", pad=6, fontweight="bold")
        ax.grid(axis="x", color="#E8ECEE", lw=.65)
        ax.axvline(0, color="#343A40", lw=.85)
        for j, label in enumerate(LABELS):
            for ref, offset, color, marker in [("neutral", -.16, "#2166AC", "o"),
                                               ("blind", .16, "#B35806", "D")]:
                r = metrics["models"][model][ref]["methods"][label]["paired_difference"]["zero"]["menu"]
                x, (low, high) = r["mean"], r["interval"]
                ax.errorbar(x, j+offset, xerr=np.array([[x-low], [high-x]]), color=color,
                            fmt=marker, ms=3.3, capsize=2, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(LABELS)-.55, -.45)
    axes[0].set_yticks(range(len(LABELS)), LABELS.values())
    fig.supxlabel("Difference in squared loss against zero forecast", fontsize=8)
    axes[1].plot([], [], "o", color="#2166AC", label="Neutral reference")
    axes[1].plot([], [], "D", color="#B35806", label="Omitted task")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=2, fontsize=6)
    for ext in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(ext), dpi=300)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("stem", type=Path)
    a = p.parse_args()
    main(json.loads(a.metrics.read_text()), a.stem)
