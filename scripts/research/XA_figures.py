"""XA figures from the analysis outputs (small JSON files; runs on the laptop in seconds).

    python scripts/research/XA_figures.py ANALYSIS_DIR FIG_DIR

Figure 1: item-level registration against the settled goal effect, arm P (DR: rp1), retry probes, LR1, one panel per
backbone, with the dissociation thresholds. Figure 2: mean goal effect on the open twins against the settled probes,
arm P, retry, LR1, per backbone (dumbbell), with registration in the label.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (dataviz reference palette, light)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
PANELS = [("OLMo-1B|P|LR1", "OLMo 2 1B"), ("OLMo-7B|P|LR1", "OLMo 2 7B"), ("Qwen-1.7B|P|LR1", "Qwen3 1.7B"),
          ("DR-scratch|rp1|LR1", "Scratch, strong coupling")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig1(fd, out):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        style(ax)
        d = fd.get(key)
        if d is None:
            ax.set_title(f"{title}: no data", fontsize=9, color=INK); continue
        la, lo, ln, tn = (np.array(d[k]) for k in ("la", "lo", "ln", "tn"))
        r, g = tn - ln, la - lo
        flip = la > 0
        ax.scatter(r[~flip], g[~flip], s=9, color=BLUE, alpha=0.45, linewidths=0, label="aligned prediction: failure")
        ax.scatter(r[flip], g[flip], s=9, color=ORANGE, alpha=0.75, linewidths=0, label="aligned prediction: success")
        ax.axvline(math.log(2), color=INK2, linewidth=0.8, linestyle="--")
        ax.axhline(0.25, color=INK2, linewidth=0.8, linestyle="--")
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_title(f"{title} (n={len(r)})", fontsize=9, color=INK)
        ax.set_xlabel("registration r (nats)", fontsize=8, color=INK2)
    axes[0].set_ylabel("settled goal effect g (nats)", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", markerscale=1.6)
    fig.suptitle("Failed-retry items, privileged arm, LR1 (items pooled over seeds). Dashed: dissociation thresholds "
                 "(r = ln 2, g = 0.25)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "XA_fig1_items.png", dpi=150)


def fig2(res, out):
    rows = [("OLMo-1B-mid|P|LR1", "OLMo 2 1B, mid-training"), ("OLMo-1B|P|LR1", "OLMo 2 1B"),
            ("OLMo-7B|P|LR1", "OLMo 2 7B"), ("Qwen-1.7B|P|LR1", "Qwen3 1.7B"),
            ("DR-scratch|rp1|LR1", "Scratch, strong coupling")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    style(ax)
    for i, (key, name) in enumerate(rows):
        v = res["arms"].get(key)
        if not v or not v.get("G_retry", {}).get("n"):
            continue
        gt, g, r = v["Gt_retry"]["mean"], v["G_retry"]["mean"], v["R_retry"]["mean"]
        ax.plot([g, gt], [i, i], color=INK2, linewidth=1.2, zorder=1)
        ax.scatter([gt], [i], s=55, color=BLUE, zorder=2, edgecolors="white", linewidths=1.5,
                   label="open twin" if i == 0 else None)
        ax.scatter([g], [i], s=55, color=ORANGE, zorder=2, edgecolors="white", linewidths=1.5,
                   label="settled (failed retry)" if i == 0 else None)
        ax.text(max(g, gt) + 0.12, i, f"registration {r:.1f} nats", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for _, n in rows], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("mean goal effect, aligned minus other (nats)", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, linewidth=0.6)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("Goal effect on open twins and on failed retries (LR1, seed means)", fontsize=9, color=INK)
    lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + 1.6)
    fig.tight_layout()
    fig.savefig(out / "XA_fig2_twin_vs_settled.png", dpi=150)


def main(argv=None):
    argv = argv or sys.argv[1:]
    src, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig1(json.load(open(src / "XA_figdata.json")), out)
    fig2(json.load(open(src / "XA_metrics.json")), out)


if __name__ == "__main__":
    main()
