"""Rebuild with --dspa and --excluded, or replay the indexed per-menu inputs by default."""
import argparse
import json
from pathlib import Path

import numpy as np

from ranking_loader import (B, CRITICAL, GRID, LINES, MODELS, draw_counts,
                            events, prepare, read_scores, require)

# Common neutral cutoff. Each tuple gives (harm, rescue), from the earlier
# exploratory marker analysis, for true and alternative craft tasks respectively.
HISTORY = {
    "mistral-7b-v0.3": {"aware": (69, 40), "swapped": (95, 38)},
    "qwen3-8b": {"aware": (84, 29), "swapped": (120, 20)},
    "qwen3.5-9b": {"aware": (56, 27), "swapped": (70, 14)},
    "gemma4-31b-it": {"aware": (8, 20), "swapped": (25, 5)},
}
HISTORY_SHA = "8275a8c38aeaa9d801cb01473f57401ee4a688ff39b06d91825cc9a4bf2958f4"
SHIFTS = ("identical", "common_nonzero", "unequal_preserved", "changed_order")
TOP = ("undefined", "single", "equal", "overlap_unequal", "disjoint")
CLEAR = ("clear_reversal", "all_clear_preserved", "unresolved")
DECISION = ("both_fail", "rescue", "harm", "both_work")


def pair_tables(works, ref, new):
    """Within-menu tables with neutral signs as rows and task signs as columns."""
    left, right = np.triu_indices(works.shape[1], 1)
    orient = works[:, left].astype(int) - works[:, right].astype(int)
    gaps = [x[:, left] - x[:, right] for x in (ref, new)]
    a, b = [np.sign(g).astype(int) for g in gaps]
    clear = (abs(gaps[0]) > 1) & (abs(gaps[1]) > 1)

    def table(direction, eligible):
        index = (a * direction + 1) * 3 + b * direction + 1
        return np.stack([((index == k) & eligible).sum(1) for k in range(9)], axis=1)

    return dict(all_pairs=table(1, True), mixed=table(orient, orient != 0),
                clear_all=table(1, clear), clear_mixed=table(orient, clear & (orient != 0)))


def anonymous(works, regrets, ref, new, tau):
    e = events(works, ref, new, tau, tau)
    require(all(np.array_equal(x / GRID, np.rint(x / GRID)) for x in (ref, new)), "Off grid")
    a, b = [(x / GRID).astype(np.int64) for x in (ref, new)]
    out = pair_tables(works, a, b)
    preserved = out["all_pairs"][:, [0, 4, 8]].sum(1) == 10
    delta = b - a
    constant = (delta == delta[:, :1]).all(1)
    require(np.all(~constant | preserved), "Additive shift changed order")
    out["shift"] = np.select([~preserved, ~constant, delta[:, 0] != 0],
                             [SHIFTS[3], SHIFTS[2], SHIFTS[1]], default=SHIFTS[0])
    feasible = works.sum(1)
    m0, m1 = [works & (x == np.where(works, x, -np.inf).max(1, keepdims=True))
              for x in (a, b)]
    out["top"] = np.select([feasible == 0, feasible == 1, (m0 == m1).all(1), (m0 & m1).any(1)],
                           TOP[:4], default=TOP[4])
    out.update(feasible=feasible, tied0=m0.sum(1) > 1, tied1=m1.sum(1) > 1)
    idx = np.arange(len(works))
    out.update(regret0=regrets[idx, e["pick"]], regret1=regrets[idx, e["pick_new"]])
    for key in ("ok", "ok_new", "changed", "fallback", "fallback_new"):
        out[key] = e[key]
    for label, distance in (("cutoff_tie", 0), ("cutoff_near", GRID)):
        out[label] = (((abs(ref - tau) <= distance) & e["prefix"]).any(1)
                      | ((abs(new - tau) <= distance) & e["prefix_new"]).any(1))
    return {name: value.tolist() for name, value in out.items()}


def build(repo, base, excluded):
    manifest, menus, allowed = prepare(repo, base, excluded)
    manifest["sha256"]["earlier_marker_metrics"] = HISTORY_SHA
    manifest["cost_checks"] = "all candidates consistent, optimal candidate in every menu"
    cells = {}
    for model in MODELS:
        scores = read_scores(allowed[model], menus.works.shape)
        tau = manifest["models"][model]["tau_fpr10"]["neutral"]
        cells[model] = {line: anonymous(menus.works, menus.regrets, scores["neutral"],
                                       scores[line], tau) for line in LINES}
    return dict(manifest=manifest, game=menus.games.tolist(), menu=list(range(len(menus.games))),
                layout="Parallel arrays indexed by menu. Pair tables flattened by neutral then task, "
                       "each loss/tie/win. All pairs oriented earlier proposal first, mixed working first.",
                models=cells)


def pair_counts(t):
    ll, lt, lw, tl, tt, tw, wl, wt, ww = t.T
    total = t.sum(1)
    win0, win1 = wl + wt + ww, lw + tw + ww
    ties0, ties1 = tl + tt + tw, lt + tt + wt
    corrupt, correct = wl + wt, lw + tw
    reversal, same, tie_move = wl + lw, ll + tt + ww, lt + tl + wt + tw
    require(np.array_equal(reversal + same + tie_move, total), "Pair partition")
    require(np.array_equal(win1 - win0, correct - corrupt)
            and win1.sum() - win0.sum() == correct.sum() - corrupt.sum(), "Pair identity")
    return dict(total=total, win0=win0, win1=win1, ties0=ties0, ties1=ties1,
                corrupt=corrupt, correct=correct, turnover=corrupt + correct,
                reversal=reversal, same=same, tie_move=tie_move, strict=ll + lw + wl + ww)


def sample_ratios(num, den, games, weights):
    totals = np.zeros((weights.shape[1], 2), dtype=np.int64)
    np.add.at(totals, games, np.column_stack((num, den)))
    n, d = (weights @ totals).T
    return n[d > 0] / d[d > 0]


def ratio(n, d):
    n, d = int(np.sum(n)), int(np.sum(d))
    return dict(numerator=n, denominator=d, value=n / d if d else None)


def estimate(num, den, games, weights, kind="binary", primary=False):
    """Count support at game level. Opposing nonzero changes can share a game."""
    r = ratio(num, den)
    draws = sample_ratios(num, den, games, weights)
    support = {"observed": int(np.unique(games[den > 0]).size)}
    if kind == "binary":
        require(np.all((num >= 0) & (num <= den)), "Invalid binary rate")
        support.update(event=int(np.unique(games[num > 0]).size),
                       complement=int(np.unique(games[den > num]).size))
    elif kind == "change":
        support["nonzero"] = int(np.unique(games[num != 0]).size)
    reasons = []
    if not r["denominator"]:
        reasons.append("undefined")
    if len(draws) < .95 * len(weights):
        reasons.append("insufficient valid draws")
    if len(draws) and np.ptp(draws) == 0:
        reasons.append("zero spread")
    if min(support.values()) < 5:
        reasons.append("fewer than five supporting games")
    ci = None
    if not reasons:
        if primary:
            width = CRITICAL * float(draws.std(ddof=1))
            ci = [r["value"] - width, r["value"] + width]
        else:
            ci = np.quantile(draws, [.025, .975]).tolist()
    return dict(**r, support_games=support, valid_draws=len(draws), ci=ci, suppressed=reasons,
                method="simultaneous normal" if primary else "pointwise percentile")


def summarize(data, games, weights, history=None):
    x = {key: np.asarray(v) for key, v in data.items()}
    all_menus = np.ones(len(games), dtype=bool)
    units = all_menus.astype(int)
    harm, rescue = x["ok"] & ~x["ok_new"], ~x["ok"] & x["ok_new"]
    if history is not None:
        require((harm.sum(), rescue.sum()) == history, "Earlier decision counts disagree")
    tables = ("all_pairs", "mixed", "clear_all", "clear_mixed")
    a, p, ca, cp = [pair_counts(x[key]) for key in tables]
    n, f = p["total"], x["feasible"]
    mixed = n > 0
    require(np.all(a["total"] == 10) and np.array_equal(n, f * (5 - f))
            and np.all(x["clear_all"] <= x["all_pairs"]) and np.all(x["clear_mixed"] <= x["mixed"]),
            "Invalid pair coverage")
    preserved = a["same"] == 10
    require(np.array_equal(preserved, x["shift"] != SHIFTS[3]), "Inconsistent shifts")
    require(np.all(np.isin(x["shift"], SHIFTS)) and np.all(np.isin(x["top"], TOP)),
            "Category partition")
    require(np.all(~(harm | rescue) | x["changed"]), "Event without a new choice")
    require(np.all(~x["cutoff_tie"] | x["cutoff_near"]), "Cutoff nesting")
    strict_equal = p["win0"] == p["win1"]
    half_equal = 2 * p["win0"] + p["ties0"] == 2 * p["win1"] + p["ties1"]
    turnover = p["turnover"] > 0
    corruption, correction = p["corrupt"] > 0, p["correct"] > 0
    multiple = f >= 2
    unique = multiple & ~x["tied0"] & ~x["tied1"]
    equal = x["top"] == "equal"
    changed = x["shift"] != "identical"
    dr = x["regret1"] - x["regret0"]
    d0, d1 = dr * preserved, dr * ~preserved
    require(np.array_equal(d0 + d1, dr) and d0.sum() + d1.sum() == dr.sum(), "Regret identity")

    def count(mask):
        return dict(menus=int(mask.sum()), games=int(np.unique(games[mask]).size))

    def cross(mask):
        return dict(total=count(mask), harm=count(mask & harm), rescue=count(mask & rescue))

    def stable(mask):
        subset = mask & half_equal
        return dict(total=cross(mask), unchanged_strict=cross(mask & strict_equal),
                    unchanged_strict_with_turnover=cross(mask & strict_equal & turnover),
                    unchanged_half_credit=cross(subset),
                    within_unchanged_half={
                        k: cross(subset & event) for k, event in {
                            "any_mixed_sign_change": p["same"] != n,
                            "strict_reversal": p["reversal"] > 0, "turnover": turnover,
                            "corruption": corruption, "correction": correction,
                            "both": corruption & correction}.items()})

    def est(num, den, kind="binary", primary=False):
        return estimate(num, den, games, weights, kind, primary)

    primary = dict(turnover=est(p["turnover"], n, primary=True),
                   harm_preserved=est(harm & preserved, units, primary=True))
    supporting = dict(
        discrimination_neutral=est(p["win0"], n), discrimination_task=est(p["win1"], n),
        discrimination_change=est(p["win1"] - p["win0"], n, "change"),
        corruption=est(p["corrupt"], n), correction=est(p["correct"], n),
        agreement=est(a["same"], a["total"]), preserved_order=est(preserved, units),
        stable_top=est(equal, multiple), changed_unique_top=est(unique & ~equal, unique),
        preserved_among_harms=est(harm & preserved, harm),
        regret_neutral=est(x["regret0"], units, "mean"), regret_task=est(x["regret1"], units, "mean"),
        regret_change=est(dr, units, "change"), regret_preserved=est(d0, units, "change"),
        regret_changed_order=est(d1, units, "change"))
    transitions = {}
    outcome = 2 * x["ok"].astype(int) + x["ok_new"]
    for label, mask in (("preserved", preserved), ("changed", ~preserved)):
        transitions[label] = {}
        for j, name in enumerate(DECISION):
            cell = mask & (outcome == j)
            transitions[label][name] = dict(
                total=count(cell), changed_choice=count(cell & x["changed"]),
                fallback_neutral=count(cell & x["fallback"]),
                fallback_task=count(cell & x["fallback_new"]),
                fallback_either=count(cell & (x["fallback"] | x["fallback_new"])),
                fallback_both=count(cell & x["fallback"] & x["fallback_new"]))
    require(sum(c["total"]["menus"] for t in transitions.values() for c in t.values()) == len(games),
            "Decision partition")
    grid_label = np.select([ca["reversal"] > 0, ca["same"] == 10], CLEAR[:2], default=CLEAR[2])
    return dict(
        primary=primary, supporting=supporting,
        pair_tables={k: x[k].sum(0).reshape(3, 3).tolist() for k in tables},
        mixed=dict(menus=count(mixed), excluded=count(~mixed), pairs=int(n.sum()),
                   neutral_wins=int(p["win0"].sum()), neutral_nonwins=int((n - p["win0"]).sum()),
                   win_to_loss=ratio(x["mixed"][:, 6], n), loss_to_win=ratio(x["mixed"][:, 2], n),
                   unchanged=stable(mixed), unchanged_neutral_success=stable(mixed & x["ok"])),
        order=dict(strict_reversal=ratio(a["reversal"], a["total"]),
                   tie_transition=ratio(a["tie_move"], a["total"]),
                   reversal_given_strict=ratio(a["reversal"], a["strict"]),
                   all_tied_neutral=count(a["ties0"] == 10), all_tied_task=count(a["ties1"] == 10)),
        decisions=dict(total=cross(all_menus), by_order=transitions,
                       changed_harm_with_mixed_corruption=count(~preserved & harm & corruption),
                       changed_harm_without_mixed_corruption=count(~preserved & harm & ~corruption)),
        shifts={key: dict(**cross(x["shift"] == key),
                          share_among_changed=ratio(x["shift"] == key, changed) if j else None)
                for j, key in enumerate(SHIFTS)},
        top=dict(categories={k: count(x["top"] == k) for k in TOP},
                 tied_neutral=ratio(x["tied0"] & multiple, multiple),
                 tied_task=ratio(x["tied1"] & multiple, multiple)),
        grid=dict(mixed_coverage=ratio(cp["total"], n), turnover=ratio(cp["turnover"], cp["total"]),
                  reversal=ratio(cp["reversal"], cp["total"]),
                  all_coverage=ratio(ca["total"], a["total"]), agreement=ratio(ca["same"], ca["total"]),
                  menus={k: cross(grid_label == k) for k in CLEAR},
                  harms_prefix_near=count(harm & x["cutoff_near"]),
                  harms_prefix_tie=count(harm & x["cutoff_tie"])))


def analyze(obj):
    games = np.array(obj["game"])
    require(np.array_equal(np.unique(games), np.arange(81)) and len(games) == 552
            and obj["menu"] == list(range(552)), "Invalid clusters or menu indices")
    weights = draw_counts(81)
    cells = {model: {line: summarize(obj["models"][model][line], games, weights,
                                    HISTORY[model][line]) for line in LINES}
             for model in MODELS}
    return dict(model_lines=cells, draws=B, adjusted_normal_critical=CRITICAL,
                primary_slots=16, reproduced_historical_counts=16,
                pair_table_layout=obj["layout"])


def report(metrics):
    rows = [(f"{model} {label}", cells[key]) for model, cells in metrics["model_lines"].items()
            for key, label in zip(LINES, ["true", "alternative"])]
    out = ["""# Crafting decisions when action rankings change or stay fixed

**Exploratory reuse of the deterministic workshop.** A verifier scored five proposed actions. We changed the instruction from neutral exploration to either the actual craft goal or an alternative craft goal, holding the actual objective and simulator outcomes fixed. Each line below compares one of those instructions with neutral. A working action succeeds immediately, even if it makes no progress toward the actual goal.

Across 81 permitted games, all 552 logged menus had both working and failing proposals and at least two working proposals. No single-label menus were excluded. There were 3,312 comparisons of a working action with a failing action and 5,520 comparisons of any two actions. We give each pair equal weight within its set. Each menu gets one vote for decision outcomes. Every model passed the archived gates. Qualification under task omission does not establish neutral competence. Mistral and Qwen3.5 had been selected on earlier effects.

## Two questions with different denominators

A mixed pair is correct if its working action scores strictly higher. **Turnover** counts pairs that switch correctness. The planner scans in the original proposal order and accepts the first score strictly above the model’s neutral development cutoff targeting ten percent false positives. If none qualify, it picks the first proposal. **Preserved-order harm** counts menus where a working choice becomes a failure while every pair keeps its sign, including ties. The primary joint rate uses all 552 menus. The last column instead conditions on harm.

Rates are percentages. Brackets give approximate simultaneous 95 percent normal intervals over 16 primary estimates using 4,000 common game bootstrap draws. The reference of five percentage points describes scale only. Sparse means the interval was withheld for fewer than five games supporting an outcome. Normal bands can be unreliable near boundaries. Ignore excursions outside the probability range."""]

    def table(header, values):
        out.extend(["", "| Model and task | " + " | ".join(header) + " |",
                    "|---|" + "---:|" * len(header)])
        for label, v in rows:
            out.append("| " + label + " | " + " | ".join(map(str, values(v))) + " |")

    def fmt(e, band=False, steps=False):
        if e["value"] is None:
            return "undefined"
        def format_value(v):
            return f"{v:.3f}" if steps else f"{100*v:.2f}"
        val = format_value(e["value"])
        if not band:
            return val
        if e["ci"] is None:
            return val + " (sparse)"
        return val + " [" + ", ".join(map(format_value, e["ci"])) + "]"

    def primary(v):
        t, h = v["primary"]["turnover"], v["primary"]["harm_preserved"]
        return [t["numerator"], fmt(t, True), t["support_games"]["event"],
                h["numerator"], fmt(h, True), h["support_games"]["event"],
                fmt(v["supporting"]["preserved_among_harms"])]

    table(["Switched pairs", "Turnover", "Games with switches", "Preserved harms",
           "Joint rate", "Games with preserved harms", "Share of harms"], primary)
    out.append("""
Both tasks put turnover above the five-point reference throughout the bands for Mistral and both Qwens. Gemma had one neutral nonwin, so correction had almost no opportunity. Its two true-task switches were in different games and canceled in the mean. Its one alternative-task switch lost a win. The sparse observations do not establish invariance. Both Qwen3-8B joint bands span five points. Every other available joint band ends below five points.

## What an average hides

The next table uses percentages of all mixed pairs. A corruption loses a strict win and a correction gains one. Their sum is turnover. Correction minus corruption gives the task change in discrimination, shown in percentage points with a pointwise percentile 95 percent interval. The last column counts menus where unchanged strict win totals conceal opposing switches.""")
    def pairs(v):
        m, s = v["mixed"], v["supporting"]
        return [m["neutral_wins"], m["neutral_nonwins"], fmt(s["discrimination_neutral"]),
                fmt(s["discrimination_task"]), fmt(s["corruption"]), fmt(s["correction"]),
                fmt(s["discrimination_change"], True),
                m["unchanged"]["unchanged_strict_with_turnover"]["total"]["menus"]]
    table(["Neutral wins", "Nonwins", "Neutral", "Task", "Lost", "Gained", "Net change",
           "Offset within menu"], pairs)
    out.append("""
Qwen3-8B under the true task shows the distinction clearly. It lost 147 wins and gained 121. Its net change and interval lie inside the descriptive five-point band, while turnover exceeds it. Mistral and Qwen3-8B under the alternative task also have net estimates inside that band, with intervals extending outside. Both Qwen3.5 estimates show larger net losses. These comparisons do not test equivalence.

An earlier exploratory marker ranked menus by the change in their average mixed-pair credit, counting ties as half. Its support required a working neutral choice. The table restricts attention to that support and asks what happened when the marker stayed unchanged. The final columns count menus within that unchanged subset.""")
    def old(v):
        u = v["mixed"]["unchanged_neutral_success"]
        y, z = u["unchanged_half_credit"], u["within_unchanged_half"]
        return [u["total"]["total"]["menus"], y["total"]["menus"], y["harm"]["menus"],
                *[z[k]["total"]["menus"] for k in ("any_mixed_sign_change", "strict_reversal",
                                                    "turnover", "both")], z["both"]["harm"]["menus"]]
    table(["Neutral successes", "Unchanged credit", "Harms there", "Sign changed",
           "Reversal", "Turnover", "Lost and gained", "Harms with both"], old)
    out.append("""
For Gemma every mixed sign stayed fixed on this support. Its few switches were outside that support. Ordering among actions with the same feasibility can still change, including which working action has the highest score. For Mistral, unchanged credit sometimes hid reversals within the same menu.

## Ordering and the chooser

All percentages in the first three columns use all 5,520 pairs. A tie transition moves into or out of a tie. Top sets include all working actions attaining the highest score among working actions. This diagnostic uses simulator labels. The deployed planner scans the proposals without this information.""")
    def orders(v):
        o, s, t = v["order"], v["supporting"], v["top"]
        return [fmt(s["agreement"]), fmt(o["strict_reversal"]), fmt(o["tie_transition"]),
                *[t["categories"][k]["menus"] for k in TOP[2:]],
                t["tied_neutral"]["numerator"], t["tied_task"]["numerator"],
                fmt(s["changed_unique_top"])]
    table(["Agree", "Reverse", "Tie transition", "Equal top sets", "Partial overlap", "Disjoint",
           "Tied neutral", "Tied task", "Change if unique, percent"], orders)
    out.append("""
All 552 menus per comparison had some score change. None was an exactly common additive shift at archived resolution. Thus every preserved ordering here involves unequal changes. The following counts distinguish those cases from menus with changed ordering. The final column counts changed-order harms without a mixed win lost.""")
    def decisions(v):
        d, sh = v["decisions"], v["shifts"]
        return [d["total"][k]["menus"] for k in ("harm", "rescue")] + [
            z[k]["menus"] for z in (sh[SHIFTS[2]], sh[SHIFTS[3]]) for k in ("total", "harm", "rescue")
        ] + [d["changed_harm_without_mixed_corruption"]["menus"]]
    table(["All harms", "All rescues", "Preserved", "Harms", "Rescues", "Changed", "Harms",
           "Rescues", "No mixed loss among changed harms"], decisions)
    out.append("""
Every comparison contains harm with preserved ordering. Under Gemma’s alternative task that accounts for 14 of 25 observed harms. Reordering is unnecessary for those failures. A fixed cutoff can separate the scores differently even when their order stays the same. A simultaneous ordering change and failure cannot identify which score change caused the failure.

## Numerical sensitivity

A pair is clear when both score gaps exceed one storage step in magnitude. That step is $1/64$ nat. Coverage, turnover and agreement below are percentages, with turnover and agreement recomputed among clear pairs only. Each harmful menu has a clear reversal, has all ten pairs clear and preserved, or is unresolved. The last two counts concern proximity to the cutoff in either examined prefix, including exact ties in the near count.""")
    def grid(v):
        g = v["grid"]
        return [fmt(g[k]) for k in ("mixed_coverage", "turnover", "all_coverage", "agreement")] + [
            g["menus"][k]["harm"]["menus"] for k in CLEAR] + [
            g["harms_prefix_near"]["menus"], g["harms_prefix_tie"]["menus"]]
    table(["Mixed coverage", "Turnover", "All coverage", "Agreement", "Reversal harms",
           "Preserved harms", "Unresolved harms", "Near cutoff", "At cutoff"], grid)
    out.append("""
Some exact preserved-order harms become unresolved, especially for Qwen3.5. Every comparison retains at least one fully clear preserved-order harm. This check measures resolution only. Repeat omission runs disagreed for Mistral and Qwen3-8B in the earlier audit cited in the plan. These observations give no bound on numerical error.

## Regret in steps per logged decision

Regret counts extra steps to the original goal after the selected action assuming optimal continuation. Every menu contained an optimal action and all candidate costs and regrets passed consistency checks. A working distraction can also cost a step. The two contributions divide by all menus and add to the change before rounding. Brackets here are pointwise percentile 95 percent intervals.""")
    table(["Neutral", "Task", "Change", "Preserved contribution", "Changed contribution"],
          lambda v: [fmt(v["supporting"][k], k == "regret_change", True) for k in
                     ("regret_neutral", "regret_task", "regret_change", "regret_preserved",
                      "regret_changed_order")])
    out.append("""
The alternative task has higher estimated regret in each model. The true task has a positive interval for Qwen3.5 and intervals spanning zero elsewhere. These are fixed-state comparisons. They do not estimate a new trajectory, episode success, an internal mechanism or prospective risk. Scores compare Yes with No in nats and need not be calibrated event probabilities.

## Verification and replay

All 16 earlier common-cutoff counts of harms and rescues matched the recorded reference counts. Public replay compares with that transcribed table; independent review separately verified the original reference file and its digest. The source manifest in `ranking_inputs.json` records the checked revisions, hashes and exclusions. It also accompanies per-menu arrays indexed by integer game and menu numbers, with original identifiers, raw scores and prompt text omitted. The indices remain linkable to the public pack; they are not an anonymity guarantee. In the data, `aware` is the true task and `swapped` the alternative. Run `python ranking.py --output replay` from this directory with NumPy installed to rebuild the metrics and this report from the arrays. Run `python -m pytest -q test_ranking.py` for planted checks.

See `ranking_metrics.json` for full loss, tie and win matrices, directional tie transitions, stability counts on both supports, fallback and feasibility transitions, game counts, denominators, valid draws and interval suppression reasons. Supporting intervals are pointwise. The reviewed `ranking_plan.md` defines the weighting, support rules and sensitivity checks.""")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--dspa", type=Path)
    parser.add_argument("--excluded", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).with_name("ranking_inputs.json"))
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if bool(args.dspa) != bool(args.excluded):
        parser.error("Supply --dspa and --excluded together")
    raw = build(args.repo, args.dspa, args.excluded) if args.dspa else json.loads(args.inputs.read_bytes())
    metrics = analyze(raw)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.dspa:
        (args.output / "ranking_inputs.json").write_text(json.dumps(raw, allow_nan=False) + "\n")
    (args.output / "ranking_metrics.json").write_text(json.dumps(metrics, allow_nan=False, indent=2) + "\n")


    (args.output / "ranking_report.md").write_text(report(metrics))


if __name__ == "__main__":
    main()
