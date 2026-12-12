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
    M: dict = {"design": "notes/research/W8b_design.md", "label": "post hoc", "status": status, "gate_inputs":
               read_json(prep / "sim.json"), "arms": {}}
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
    prim = interaction(eps, "P", "S")
    prim["reading"] = AN.reading(prim, MARGIN) if M["arms"]["S"]["competent_all_seeds"] else (
        "comparator not adequate" if prim["n"] == len(TRAIN_SEEDS) else "not computed")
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
    w("## Primary: P's line cost minus S's\n")
    if "ci95" in p:
        w(f"Estimate {pts(p['estimate'])} (95% interval {pts(p['ci95'][0])} to {pts(p['ci95'][1])}; 90% interval "
          f"{pts(p['ci90'][0])} to {pts(p['ci90'][1])}); p = {p['p']:.3f}. Per seed: " + "; ".join(
              f"seed {q['seed']}: {pts(q['mean'])} ({pts(q['ci95'][0])} to {pts(q['ci95'][1])})" for q in p["per_seed"])
          + (" **(seeds disagree in sign)**" if p["seeds_disagree"] else "") + ".\n")
    w(f"**Reading: {p['reading']}.** (Margin ±{100 * MARGIN:.0f} points; S must be competent in every seed.)\n")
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
