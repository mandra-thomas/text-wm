"""Audit plots using only generated aggregate outputs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

out = Path(__file__).parent
m = json.loads((out / "outputs/metrics.json").read_text())
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.05), layout="constrained")
colors = {"obs": "#187273", "yn": "#7955a0"}
labels = {"obs": "Next observation", "yn": "Yes/no"}
model = m["option_c"]["llama3.1-8b"]
for mode in ("obs","yn"):
    d = model[mode]
    roc = d["pooled"]
    axes[0].plot(roc["fpr"], roc["tpr"], color=colors[mode], label=labels[mode])
    axes[1].step(roc["tpr"], roc["precision"], color=colors[mode], where="pre", label=labels[mode])
    pts = list(d["crossfit"]["operating"].values())
    axes[0].scatter([p["fpr"] for p in pts], [p["tpr"] for p in pts], color=colors[mode], marker="o", s=19)
    axes[0].scatter(d["zero"]["fpr"], d["zero"]["tpr"], color=colors[mode], marker="x", s=46)
axes[0].axline((0,0),(1,1), color=".75", ls=":")
axes[0].set(xlabel="False acceptance", ylabel="True acceptance", title="Ranking and threshold use")
axes[1].axhline(model["obs"]["prevalence"], color=".6", ls=":", label="Working-action prevalence")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision and recall")
axes[0].legend(loc="lower right", frameon=False)
axes[1].legend(loc="lower left", frameon=False)
for i, mode in enumerate(("obs", "yn")):
    d = model[mode]
    bars = [d["zero"]["fpr"],d["crossfit"]["operating"]["0.05"]["fpr"],
            d["zero"]["tpr"],d["crossfit"]["operating"]["0.05"]["tpr"]]
    axes[2].bar([j + i*.35-.175 for j in range(4)], bars, width=.35, color=colors[mode])
axes[2].set_xticks(range(4), ["Failure\nzero", "Failure\nheld-out", "Works\nzero", "Works\nheld-out"])
axes[2].set(ylabel="Share accepted", title="Cutoff fitted on other games")
for ax in axes:
    ax.spines[["right","top"]].set_visible(False)
fig.suptitle("Llama-3.1-8B, goal-blind opening moves on 134 ALFWorld games", x=.02, ha="left")
fig.savefig(out / "option_c_thresholds.png", dpi=170)
