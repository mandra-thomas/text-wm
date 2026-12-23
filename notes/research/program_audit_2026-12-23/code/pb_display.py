"""Text and figures from admitted numeric summaries. No access to the archive."""
from io import BytesIO

import numpy as np

from pb_analysis import CONTROLS, FORECASTS, COMPONENTS, TYPICAL, PATTERN, PANELS, ROLES
from pb_inputs import WORLDS, SEEDS

LABEL = dict(episode="Episode", step="Step", zero="Additive zero", length="Length",
             length_band="Length and band", equal_world="Equal worlds", LR1="LR1", LR9="LR9")
NAMES = ("20% mixture", "20% same information", "50% mixture", "50% same information",
         "20% increment", "50% increment", "Interaction")


def pretty(v):
    if isinstance(v, str):
        return v
    if v is None:
        return "—"
    if isinstance(v, (tuple, list, np.ndarray)):
        return "["+", ".join(map(pretty, v))+"]"
    return f"{v:.6g}"


def report(m):
    lines = ["# Does the episode forecast predict which histories change?",
             "", "This retrospective comparison uses OLMo-2-0425-1B and twelve paired training seeds. "
             "The mixture includes 10% privileged episodes. Both players explore at 20% or 50%. "
             "Within each rate the increment subtracts same-information training from mixture training. "
             "The interaction subtracts the 50% increment from the 20% increment. "
             "The outcome is the named-minus-other reply score beyond exact interventional evidence, in nats. "
             "Both task lines are also compared with the neutral task below.", "",
             "LR1 makes the task uninformative. LR9 makes it informative. Each world contributes 900 fixed "
             "random-tester probe IDs with equal weights, including repeated histories and queries "
             "(748 distinct pairs in LR1 and 738 in LR9). Each evidence band has 300 IDs. The aligned exact "
             "probability cutoffs are 0.08 and 0.30 with equality assigned to the higher band. "
             "The quotas do not estimate deployment frequencies. Evidence can differ across worlds within a band.",
             "", "All 96 allowed runs and 259,200 selected scores passed admission. "
             "The published PB-E3A gate reports 72 completed, valid and competent runs across its original "
             "three arms. Its original rule required at least half valid and at least half of valid runs competent. "
             "No new TLD competence screen was applied. All 56 historical observed levels and 12 simulator "
             "means matched the published values within the frozen tolerance.", "",
             "## Paired forecast comparisons", "",
             "A positive gain is lower squared error for the episode forecast. The step learner mixes policies "
             "at each action. Additive zero predicts no interaction. The length control replaces each episode "
             "forecast with the forecast mean at that length in that world. Neither simulator is a newly "
             "trained step-mixture arm. The zero control does not assess equal ratios.", "",
             "The nine two-sided Student comparisons use eleven degrees of freedom with Holm adjustment. "
             "Intervals measure training-seed variation conditional on this panel and assume independent, "
             "approximately normal seed gains. Bonferroni intervals target simultaneous 95% coverage. "
             "Numerically constant cells have no interval or inferential reading and enter adjustment at one. "
             "Unresolved comparisons leave the direction open.", ""]

    def table(header, rows):
        lines.extend(["| "+" | ".join(header)+" |", "|"+"---|"*len(header)])
        for row in rows:
            lines.append("| "+" | ".join(map(pretty, row))+" |")
        lines.append("")

    table(("World", "Control", "Gain in squared nats", "95% interval", "Half-width", "Bonferroni interval",
           "Half-width", "Raw p", "Holm p", "Decision", "Absolute-error gain in nats"),
          [(LABEL[p], LABEL[c], r["mean"], r["ci95"], r["half_width"], r["bonferroni_ci"],
            r["bonferroni_half_width"], r["p"], r["holm"], r["decision"], r["absolute_error"]["mean"])
           for p in PANELS for c in CONTROLS for r in [m["tests"][p+"."+c]]])
    lines.extend(["The equal-world gain clears all three controls." if m["pooled_advantage"] else
                  "The equal-world comparisons do not establish an advantage over all three controls.",
                  "All six separate world comparisons also meet the win criterion."
                  if m["pooled_and_each_world_advantage"] else
                  "The full conjunction across the pooled and separate world comparisons is unestablished.",
                  "A loss to the length control challenges the episode learner’s within-length magnitudes. "
                  "Excess amplitude can offset positive alignment. A win alone establishes neither absolute "
                  "calibration nor a unique mechanism.", "", "### Sensitivity to seeds and history length", "",
                  "Vectors follow seed order 3 through 14, or omitted lengths zero through five. "
                  "Each length omission renormalizes the remaining probes inside each world first. "
                  "Only strict changes of sign are flagged.", ""])
    for name, r in m["tests"].items():
        lines.extend([f"**{name}** has {r['positive']} positive, {r['negative']} negative and {r['tied']} tied gains. "
                      f"Reversing seed omissions {r['reversing_seeds']}. Reversing length omissions {r['reversing_lengths']}.",
                      "", "Seed gains "+pretty(r["by_seed"]), "", "Leave-one-seed-out means "+pretty(r["leave_one_seed_out"]),
                      "", "Leave-one-length-out means "+pretty(r["leave_one_length_out"]), ""])
    lines.extend(["## Forecast losses", "", "Run losses are averaged after scoring individual seeds. "
                  "Root mean squared error takes the root after aggregation. The separately scored pattern "
                  "of per-probe seed means is less noisy. Its squared-error gain is algebraically identical "
                  "to the average run gain. Absolute-error gains can differ.", ""])
    for p in PANELS:
        res = m["results"][p]
        ls = res["all"] if p == "equal_world" else res["groups"]["all"]["loss"]
        lines.extend(["### "+LABEL[p], ""])
        table(("Forecast", "Run MSE", "Run RMSE", "Run MAE", "Pattern MSE", "Pattern RMSE", "Pattern MAE"),
              [(LABEL[k], ls["mse."+k]["average_seed_loss"], ls["rmse."+k]["root_of_average_mse"],
                ls["mae."+k]["average_seed_loss"], *[ls[z+"."+k][PATTERN] for z in ("mse", "rmse", "mae")])
               for k in FORECASTS])
        lines.extend(["The length-control gain subtracts the amplitude penalty "
                      +pretty(ls["amplitude_penalty"]["average_seed_loss"])+" from twice the within-length alignment "
                      +pretty(ls["twice_alignment"]["average_seed_loss"])+". The gain of the finer length-and-band "
                      "control over length is "+pretty(ls["gain.finer_over_length"]["average_seed_loss"])+
                      " and the episode gain over that finer control is "+
                      pretty(ls["gain.length_band"]["average_seed_loss"])+
                      " squared nats. These are descriptive decompositions.", ""])
        if p == "equal_world":
            continue
        move = res["groups"]["all"]["movement"]

        def value(key, stat="signed"):
            return move[key][TYPICAL][stat]

        table(("Component", "Observed excess", "Episode", "Observed less episode", "Step", "Observed less step"),
              [(label, value("excess.named_other."+k), res["theory"]["episode"][k], value("error.episode."+k),
                res["theory"]["step"][k], value("error.step."+k)) for k, label in zip(COMPONENTS, NAMES)])
        table(("Component", "Named vs neutral raw", "Other vs neutral raw", "Named vs other raw",
               "Named vs neutral excess", "Other vs neutral excess", "Named vs other excess"),
              [(label, *[value(f"{typ}.{role}.{k}") for typ in ("raw", "excess") for role in ROLES])
               for k, label in zip(COMPONENTS, NAMES)])
        lines.extend(["Mean absolute movement averages itemwise magnitudes. Gross increases and decreases "
                      "refer to absolute excess, without any assertion about realized harm. The interaction "
                      "row differences the two magnitude changes at the item level before splitting by sign.", ""])
        table(("Reference", "Change", "Net magnitude change", "Descriptive 95% interval", "Gross increase",
               "Gross decrease", "Mean absolute movement"),
              [(role.replace("_", " vs "), label, d["net"]["mean"], d["net"]["ci95"], d["gross_increase"]["mean"],
                d["gross_decrease"]["mean"], d["mean_absolute_movement"]["mean"])
               for role in ROLES for k, label in zip(COMPONENTS[4:], NAMES[4:]) for d in [res["magnitude"][role][k]]])
        table(("Group", "IDs", "Mean interaction", "Absolute movement", "Normalized cancellation",
               "Episode gain over step", "Over zero", "Over length", "Over length and band"),
              [(key, row["count"], v["signed"], v["absolute"], v["normalized_cancellation"],
                *[row["loss"]["gain."+c]["average_seed_loss"] for c in (*CONTROLS, "length_band")])
               for key, row in res["groups"].items() for v in [row["movement"]["excess.named_other.interaction"][TYPICAL]]])
    lines.extend(["## Interpretation and reconstruction", "",
                  "Normalized cancellation is one minus the magnitude of the signed mean divided by mean absolute "
                  "movement. It and signed directional consistency are suppressed at or below 0.01 nat of mean "
                  "absolute movement. Run cancellation can include finite-seed noise. Average within-seed "
                  "cancellation excludes the separate between-seed term. Partition vectors give within-group, "
                  "between-group and total cancellation in that order. Length and band partitions overlap.", "",
                  "Simulator forecasts are stored signed excesses, rounded to ten decimal places. The generator "
                  "clipped probabilities at one billionth from the endpoints. Whether clipping bound these "
                  "predictions is unknown. No new clipping or scaling was applied. Exact neutral forecasts "
                  "are unavailable. Shared low-precision inference and reply boundaries can affect scores. "
                  "The straddle counts and candidate-pair mass distributions are diagnostics only. "
                  "These uncertain probes do not establish actual outcomes, event calibration or planner regret.", "",
                  "The JSON metrics include all groups and checks. The compressed probe metadata gives the ordered "
                  "IDs, lengths, bands, exact probabilities in named, other, neutral order and six simulator fields. "
                  "The compressed blocks contain raw task-minus-neutral differences in that ID order for M10, S, "
                  "M10m and S5, with named then other within arm. They omit individual reply scores. To recover excess, "
                  "subtract the matching exact logit difference. The compressed seed distributions use seed order "
                  "3 through 14. Input hashes and software versions are in `inputs.json`.", ""])
    return "\n".join(lines)


def figure(m, plot):
    from matplotlib.figure import Figure
    from matplotlib import colormaps
    fig = Figure(figsize=(13, 10), layout="constrained")
    axes = fig.subplots(2, 2)
    colors = colormaps["viridis"](np.linspace(.05, .9, 6))
    for ax, w in zip(axes[0], WORLDS):
        f, y, length = plot[w]
        lo, hi = min(f.min(), y.min()), max(f.max(), y.max())
        ax.plot([lo, hi], [lo, hi], "--", color=".45", linewidth=1)
        for k, color in enumerate(colors):
            take = length == k
            ax.scatter(f[take], y[take], color=color, alpha=.48, s=13, edgecolors="none", label=str(k))
        ax.set(title=w+"  ·  fixed probe IDs", xlabel="Episode interaction forecast (nats)",
               ylabel="Seed-mean observed interaction (nats)")
        ax.legend(title="History length", ncol=3, fontsize=8)
    ax = axes[1, 0]
    ax.axvline(0, color=".65", linewidth=1)
    labels = []
    for p in PANELS:
        for c in CONTROLS:
            r = m["tests"][p+"."+c]
            j = len(labels)
            labels.append(LABEL[p]+" · "+LABEL[c])
            if r["constant"]:
                ax.plot(r["mean"], j, marker="x", color="black")
            else:
                ax.errorbar(r["mean"], j, xerr=r["bonferroni_half_width"], color="#91b7cd", lw=2, capsize=3)
                ax.errorbar(r["mean"], j, xerr=r["half_width"], color="#164c72", lw=4, fmt="o")
    ax.set(yticks=range(len(labels)), yticklabels=labels, title="Episode gain over each control",
           xlabel="Squared nats  ·  dark 95%, light Bonferroni")
    ax.invert_yaxis()
    ax = axes[1, 1]
    ax.axvline(0, color=".65", linewidth=1)
    for j, w in enumerate(WORLDS):
        move = m["results"][w]["groups"]["all"]["movement"]
        for k, name in enumerate(("episode", "step")):
            values = [move[f"error.{name}.{c}"][TYPICAL]["signed"] for c in COMPONENTS]
            ax.scatter(values, np.arange(len(values))+.12*(2*j+k-1.5), marker=("o", "^")[k],
                       color=("#16577f", "#b2501b")[j], label=w+" · "+LABEL[name])
    ax.set(yticks=range(len(NAMES)), yticklabels=NAMES, title="Arm, increment and interaction errors",
           xlabel="Observed excess minus forecast (nats)")
    ax.invert_yaxis()
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.suptitle("OLMo-2-0425-1B  ·  10% privileged episodes at two exploration rates", size=15)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    return buf.getvalue()
