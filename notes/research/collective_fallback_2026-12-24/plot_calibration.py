"""Plot the prespecified five-bin calibration summaries from the scored release."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())["models"]
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 7.5), sharex=True, sharey=True,
                             layout="constrained")
    for row, (name, model) in enumerate((("Qwen3.5-9B", "qwen3.5-9b"),
                                         ("Gemma-4-31B-it", "gemma4-31b-it"))):
        record = metrics[model]["aware-blind"]
        for col, (endpoint, label) in enumerate((("f1", "All actions rejected"),
                                                 ("harm", "Harmful new fallback"))):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color="#a8a8a8", linewidth=1, linestyle="--")
            event = record[endpoint]
            for arm, marker, color, title in (
                ("independent", "o", "#3a5da8", "Independent"),
                ("covariance", "s", "#a54823", "Covariance"),
            ):
                if arm not in event["forecasts"]:
                    continue
                bins = [v for v in event["forecasts"][arm]["bins"] if v["menus"]]
                ax.plot([v["predicted"] for v in bins], [v["observed"] for v in bins],
                        color=color, marker=marker, linewidth=1.1, markersize=4, label=title)
            ax.set_title(f"{name} · {label}", fontsize=10)
            ax.text(.03, .96, f'{event["count"]} events in {event["positive_games"]} games',
                    va="top", transform=ax.transAxes, fontsize=8)
            ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025))
            ax.grid(alpha=.19, linewidth=.6)
            if row == 1:
                ax.set_xlabel("Mean forecast")
            if col == 0:
                ax.set_ylabel("Observed frequency")
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Calibration on open CED-Craft games" + chr(10) + "Actual objective versus omission",
                 fontsize=13)
    fig.savefig(args.output, dpi=175)


if __name__ == "__main__":
    main()
