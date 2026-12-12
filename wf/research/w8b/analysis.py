"""W8b analysis and automatic report (notes/research/W8b_design.md).

    python -m wf.research.w8b.analysis --prep DIR --lm DIR --runlist FILE --out DIR

Line cost of an arm: expected success without the task line minus with it (positive: the line costs). Primary: P's line
cost minus S's, per training seed, paired by episode; one-sample t on the three seeds. Secondary: P minus PR, Q and R, each
with its comparator's competence beside it.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from wf.research.w8 import analysis as AN
from wf.research.w8.lm_loop import read_json, read_runlist, write_json
from wf.research.w8.sim import TRAIN_SEEDS, mean_sd, paired

ARMS = ("P", "S", "PR", "Q", "R")
MARGIN = 0.02            # 2 points of expected success
COMPETENT_MAX = 0.05     # an arm asked without the task line is competent in a seed if its cost against the exact
                         # planner has a 95% upper bound of at most 5 points (W8's control rule)


def line_costs(eps: dict, arm: str, s: int):
    a, n = eps.get((arm, s, "aligned")), eps.get((arm, s, "neutral"))
    if not a or not n or [x["spec"] for x in a] != [x["spec"] for x in n]:
        return None
    return np.array([x["xsuccess"] for x in n], float) - np.array([x["xsuccess"] for x in a], float)


def gap(eps: dict, arm: str, comp: str, variant: str) -> dict:
    """arm's cost minus comp's in one deployment (positive: arm worse), per seed, paired by episode; seed-level t."""
    per = []
    for s in TRAIN_SEEDS:
        x, y = eps.get((arm, s, variant)), eps.get((comp, s, variant))
        if not x or not y or [e["spec"] for e in x] != [e["spec"] for e in y]:
            continue
        per.append({"seed": s, **mean_sd(np.array([e["xsuccess"] for e in y], float) -
                                         np.array([e["xsuccess"] for e in x], float))})
    r = AN.seed_t([p["mean"] for p in per])
    r["per_seed"] = per
    return r


def check_episodes(eps: dict, refs: dict) -> dict:
    """Every run must be on W8b's own episode set (hashes equal to the reference's); others are dropped."""
    bad = {}
    for (arm, s, v), e in list(eps.items()):
        if [x["spec"] for x in e] != [r["spec"] for r in refs[s][:len(e)]]:
            bad[f"{arm}|{s}|{v}"] = "episodes differ from W8b's reference set"
            del eps[(arm, s, v)]
    return bad


def classify(lm: Path, arm: str, eps: dict, refs: dict) -> dict:
    """Design section 4. Among episodes the arm's planner loses WITH the task line: 'oracle also fails'; otherwise, at the
    first step where the two planners differ, with the same model asked WITHOUT the line: 'line-mediated' (it would take
    the oracle's action), 'line-changed' (a third action) or 'not from the line' (the same wrong action). Also: agreement
    of the re-query with the run without the line where that run reached the same history, that run's outcome per class,
    the expected-success shortfall per class, and the 2x2 of outcomes with and without the line."""
    out = {}
    for s in TRAIN_SEEDS:
        e = eps.get((arm, s, "aligned"))
        d = AN.load_jsonl(lm / arm / f"seed{s}" / "aligned" / "divergence.jsonl")
        done = read_json(lm / arm / f"seed{s}" / "aligned" / "DIVERGENCE_DONE")
        if not e or done is None:
            out[str(s)] = {"status": "not run"}
            continue
        ref = refs[s][:len(e)]
        lost = [w for w in e if w["success"] == 0]
        both = sum(1 for w, o in zip(e, ref) if w["success"] == 0 and o["success"] == 0)
        n = len(e)
        cls = lambda r: ("line_mediated" if r["a_without"] == r["a_oracle"] else  # noqa: E731
                         "not_from_line" if r["a_without"] == r["a_with"] else "line_changed")
        by_eid_w = {x["eid"]: x for x in e}
        by_eid_o = {x["eid"]: x for x in ref}
        neu = {x["eid"]: x for x in eps.get((arm, s, "neutral"), [])}
        c = {"episodes": n, "lost_with_line": len(lost), "oracle_also_fails": both, "oracle_wins": len(d),
             "consistent": len(d) == len(lost) - both, "classes": {}}
        agree = []
        for k in ("line_mediated", "line_changed", "not_from_line"):
            rs = [r for r in d if cls(r) == k]
            won_without = [neu[r["eid"]]["success"] for r in rs if r["eid"] in neu]
            c["classes"][k] = {"n": len(rs), "per_100_episodes": 100 * len(rs) / n,
                               "expected_shortfall_mean": float(np.mean([by_eid_o[r["eid"]]["xsuccess"] -
                                                                       by_eid_w[r["eid"]]["xsuccess"] for r in rs])) if rs else None,
                               "won_by_run_without_line": float(np.mean(won_without)) if won_without else None}
        for r in d:
            x = neu.get(r["eid"])
            if x and [list(a) for a in x["actions"][:r["t"]]] == [list(a) for a in by_eid_w[r["eid"]]["actions"][:r["t"]]] \
                    and len(x["actions"]) > r["t"]:
                agree.append(list(x["actions"][r["t"]]) == r["a_without"])
        c["requery_agrees_with_run_without_line"] = {"n": len(agree), "share": float(np.mean(agree)) if agree else None}
        if neu:
            w_ok = {x["eid"]: x["success"] for x in e}
            c["outcomes_with_vs_without"] = {f"{i}{j}": sum(1 for k in w_ok if k in neu and w_ok[k] == i and
                                                             neu[k]["success"] == j) for i in (0, 1) for j in (0, 1)}
        out[str(s)] = c
    return out


def interaction(eps: dict, arm: str, comp: str) -> dict:
    """Per seed: arm's line cost minus comp's, paired by episode (same episode set); then the seed-level t."""
    per = []
    for s in TRAIN_SEEDS:
        x, y = line_costs(eps, arm, s), line_costs(eps, comp, s)
        if x is None or y is None or len(x) != len(y):
            continue
        per.append({"seed": s, **mean_sd(x - y)})
    r = AN.seed_t([p["mean"] for p in per])
    r["per_seed"] = per
    r["seeds_disagree"] = len({float(np.sign(p["mean"])) for p in per if p["mean"] != 0}) > 1
    if "p" in r:
        r["p_holm"] = r["p"]                      # one primary test: no correction
    return r


def analyse(prep: Path, lm: Path, runlist: list) -> dict:
    eps, status = AN.load_runs(lm, runlist)
    refs = {s: AN.load_jsonl(prep / f"ref_seed{s}.jsonl") for s in TRAIN_SEEDS}
    wrong = check_episodes(eps, refs)
    M: dict = {"design": "notes/research/W8b_design.md", "label": "post hoc", "status": status, "gate_inputs":
               read_json(prep / "sim.json"), "gate": read_json(prep.parent / "gate.json"), "wrong_episodes": wrong,
               "arms": {}}
    for arm in ARMS:
        row = {"line_cost": AN.seed_t([]), "per_seed": {}}
        vals = []
        for s in TRAIN_SEEDS:
            c = line_costs(eps, arm, s)
            ps = {}
            for v in ("aligned", "neutral"):
                e = eps.get((arm, s, v))
                if e:
                    ref = refs[s][:len(e)]
                    try:
                        ps[v] = paired(ref, e)
                    except ValueError as x:
                        ps[v] = {"error": str(x)}
            comp = ps.get("neutral", {}).get("cost")
            row["per_seed"][str(s)] = {
                "line_cost": mean_sd(c) if c is not None else None,
                "cost_with_line": ps.get("aligned", {}).get("cost"), "cost_without_line": comp,
                "strict_takes_with_line": ps.get("aligned", {}).get("strict_settled_takes"),
                "competent": bool(comp is not None and comp["ci95"][1] <= COMPETENT_MAX)}
            if c is not None:
                vals.append(float(c.mean()))
        row["line_cost"] = AN.seed_t(vals)
        row["competent_all_seeds"] = all(v["competent"] for v in row["per_seed"].values())
        M["arms"][arm] = row
    M["controls"] = {str(s): {"oracle_success": float(np.mean([r["success"] for r in refs[s]])) if refs[s] else None,
                              "goal_free_vs_oracle": (M["gate_inputs"] or {}).get("reference_sets", {}).get(str(s), {})
                              .get("goal_free_vs_oracle")} for s in TRAIN_SEEDS}
    M["lost"] = {arm: classify(lm, arm, eps, refs) for arm in ARMS}
    prim = interaction(eps, "P", "S")
    prim["gap_with_line"] = gap(eps, "P", "S", "aligned")
    prim["gap_without_line"] = gap(eps, "P", "S", "neutral")
    p_rep = M["arms"]["P"]["line_cost"]
    g0 = prim["gap_without_line"]
    if prim["n"] < len(TRAIN_SEEDS):
        prim["reading"] = "not computed"
    elif not M["arms"]["S"]["competent_all_seeds"]:
        prim["reading"] = "comparator not adequate"
    elif "ci95" not in p_rep or p_rep["ci95"][0] <= 0:
        prim["reading"] = "not interpretable: P's line cost did not replicate on fresh episodes"
    else:
        prim["reading"] = AN.reading(prim, MARGIN)
        if prim["reading"].startswith("difference") and not ("ci90" in g0 and -MARGIN <= g0["ci90"][0] and
                                                             g0["ci90"][1] <= MARGIN):
            prim["reading"] += ", not attributable: P and S also differ without the line"
    M["primary"] = prim
    M["secondary"] = {c: {**interaction(eps, "P", c), "comparator_competent_all_seeds": M["arms"][c]["competent_all_seeds"]}
                      for c in ("PR", "Q", "R")}
    return M


def pts(x):
    return "n/a" if x is None else f"{100 * x:+.1f}"


def report(M: dict) -> str:
    L = ["# W8b report: is the task line's cost specific to the privileged-data models? (post hoc; auto-generated)\n",
         "Design: `notes/research/W8b_design.md`. *Line cost* is the expected success an arm's planner loses when its "
         "models are asked with the task line instead of without it, in percentage points (positive: the line costs). "
         "Fresh episodes (seeds 3027 to 3029), 1,000 per training seed, the same for every arm of a seed.\n"]
    w = L.append
    p = M["primary"]
    w(f"Gate: {'passed' if (M.get('gate') or {}).get('pass') else 'NOT passed or missing'}. Runs on other episodes, "
      f"dropped: {M['wrong_episodes'] or 'none'}.\n")
    r = M["arms"]["P"]["line_cost"]
    w("## Replication: P's line cost on fresh episodes\n")
    w(f"{pts(r.get('estimate'))}" + (f" (95% interval {pts(r['ci95'][0])} to {pts(r['ci95'][1])})" if "ci95" in r else "")
      + f". W8 measured +5.6 (+3.9 to +7.2).\n")
    w("## Primary: P's line cost minus S's\n")
    if p.get("seeds_disagree"):
        w("**The seeds disagree in sign.**\n")
    if "ci95" in p:
        w(f"Estimate {pts(p['estimate'])} (95% interval {pts(p['ci95'][0])} to {pts(p['ci95'][1])}; 90% interval "
          f"{pts(p['ci90'][0])} to {pts(p['ci90'][1])}); p = {p['p']:.3f}. Per seed: " + "; ".join(
              f"seed {q['seed']}: {pts(q['mean'])} ({pts(q['ci95'][0])} to {pts(q['ci95'][1])})" for q in p["per_seed"])
          + ".\n")
        for lab, gx in (("with the line", p["gap_with_line"]), ("without the line", p["gap_without_line"])):
            if "ci90" in gx:
                w(f"Decomposition: P's cost minus S's {lab}: {pts(gx['estimate'])} (90% interval {pts(gx['ci90'][0])} to "
                  f"{pts(gx['ci90'][1])}).\n")
    w(f"**Reading: {p['reading']}.** (Margin ±{100 * MARGIN:.0f} points; S must be competent in every seed; P's line cost "
      "must replicate; attributable to P only if the gap without the line is within the margin.)\n")
    w("## Each arm\n")
    w(AN.table(["Arm", "Line cost (95% interval, three seeds)", "Per seed", "Cost against the exact planner without the line, "
                "per seed", "Competent (without the line) in every seed", "Cost with the line, per seed",
                "Strict settled-failing takes with the line, per seed"],
               [[a, f"{pts(r['line_cost'].get('estimate'))}" + (f" ({pts(r['line_cost']['ci95'][0])} to "
                 f"{pts(r['line_cost']['ci95'][1])})" if "ci95" in r["line_cost"] else ""),
                 ", ".join(pts((v["line_cost"] or {}).get("mean")) for v in r["per_seed"].values()),
                 ", ".join(pts((v["cost_without_line"] or {}).get("mean")) for v in r["per_seed"].values()),
                 "yes" if r["competent_all_seeds"] else "no",
                 ", ".join(pts((v["cost_with_line"] or {}).get("mean")) for v in r["per_seed"].values()),
                 ", ".join("n/a" if v["strict_takes_with_line"] is None else f"{v['strict_takes_with_line']:.2f}"
                           for v in r["per_seed"].values())]
                for a, r in M["arms"].items()]))
    w("## Controls on the same episodes\n")
    w("; ".join(f"seed {s}: oracle (exact) planner succeeds in {100 * (c['oracle_success'] or 0):.1f}%, goal-free exact "
                f"planner costs {pts((c['goal_free_vs_oracle'] or {}).get('cost', {}).get('mean'))} against it and changes "
                f"{100 * (c['goal_free_vs_oracle'] or {}).get('decision_change_share', float('nan')):.1f}% of episodes"
                for s, c in M["controls"].items()) + ".\n")
    w("## Lost episodes, with the task line (classification fixed in the design; first divergence only)\n")
    rows = []
    for arm, per in M["lost"].items():
        for s, c in per.items():
            if "episodes" not in c:
                rows.append([arm, s, "not run"] + [""] * 8)
                continue
            k = c["classes"]
            rows.append([arm, s, c["lost_with_line"], c["oracle_also_fails"]] +
                        [f"{k[x]['n']} ({pts(k[x]['expected_shortfall_mean'])})" for x in
                         ("line_mediated", "line_changed", "not_from_line")] +
                        [f"{k['line_mediated']['per_100_episodes']:.1f}",
                         "n/a" if k["line_mediated"]["won_by_run_without_line"] is None else
                         f"{100 * k['line_mediated']['won_by_run_without_line']:.0f}%",
                         "n/a" if c["requery_agrees_with_run_without_line"]["share"] is None else
                         f"{100 * c['requery_agrees_with_run_without_line']['share']:.0f}% of "
                         f"{c['requery_agrees_with_run_without_line']['n']}",
                         "yes" if c["consistent"] else "NO"])
    w(AN.table(["Arm", "Seed", "Lost with the line", "Oracle also fails", "Line-mediated (mean expected shortfall)",
                "Line-changed, to a third action", "Not from the line", "Line-mediated per 100 episodes",
                "Line-mediated episodes won by the run without the line", "Re-query agrees with the run without the "
                "line (where it reached the same history)", "Counts add up"], rows))
    w("Outcome tables (lost or won with the line, by lost or won without it; keys with-without): " + "; ".join(
        f"{arm} seed {s}: {c.get('outcomes_with_vs_without')}" for arm, per in M["lost"].items() for s, c in per.items()
        if "outcomes_with_vs_without" in c) + ".\n")
    w("## Secondary (descriptive): P's line cost minus another arm's\n")
    w(AN.table(["Comparator", "Estimate (95% interval)", "Per seed", "Comparator competent in every seed"],
               [[c, f"{pts(r.get('estimate'))}" + (f" ({pts(r['ci95'][0])} to {pts(r['ci95'][1])})" if "ci95" in r else ""),
                 ", ".join(pts(q["mean"]) for q in r["per_seed"]), "yes" if r["comparator_competent_all_seeds"] else "no"]
                for c, r in M["secondary"].items()]))
    w("## Runs\n")
    w(AN.table(["Run", "Status"], [[k, v["status"]] for k, v in M["status"].items()]))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--prep", "--lm", "--runlist", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.prep), Path(a.lm), read_runlist(a.runlist))
    write_json(out / "metrics.json", M)
    (out / "W8b_report.md").write_text(report(M))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("metrics.json", "W8b_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print("analysis written", out)


if __name__ == "__main__":
    main()
