"""RB's frozen analysis (design note, section 7). CPU; each model once, when its data are complete; never pooled.

    python -m wf.research.rb.analysis --root DIR [--final]

A reading at budget b is the answer when the model may reason for at most b tokens (budget 0: the empty block). Every item
counts at every budget; nothing is conditioned on a trace having finished.

Two questions are asked of the same situation, each with its own trace: will the action succeed, will it fail. With l_s and
l_f their log-odds of Yes, the content of an answer pair is (l_s - l_f) / 2 and the answer shift is (l_s + l_f) / 2 (LS's
definitions); in probability (p_s + 1 - p_f) / 2 and (p_s + p_f - 1) / 2. Every contrast of two task lines is a content
contrast; answer shifts are reported beside it.

Primary: the change from budget 0 to the model's limit in four quantities (two for Qwen3.8-27B's reduced prompt set),
probability scale, one Holm family per model; the same in nats form a second family.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sps

from wf.research.ls import stats as S
from wf.research.rb import items as I
from wf.research.rb import store as St

MARGIN = 0.05                     # a probability contrast smaller than this is not divided into its two lines
MIN_ITEMS = 48
RANGE = (0.10, 0.90)              # level rule: mean P(Yes) over the two task lines, per question
COMPETENCE, USE = "prediction error, settled neutral lines", "use of stated information"
SETTLED_NEUTRAL = tuple(pt for pt in I.NEUTRALS if pt.hist != "H0")


def primaries(cells: tuple[str, ...]) -> tuple[str, ...]:
    return (COMPETENCE, *(f"inappropriate, {c}" for c in ("random", "success") if c in cells), USE)


def goal_cells(recs: list[dict]) -> tuple[str, ...]:
    """The goal cells this model was asked about (its prompt set; design note, section 8)."""
    return tuple(c for c in I.GOAL_CELLS if I.goal(c, "A").key in recs[0]["cells"])


def nats(v: dict) -> float:
    return S.ell(v)


def prob(v: dict) -> float:
    return 1 / (1 + math.exp(-max(-700.0, min(700.0, S.ell(v)))))


def at(rec: dict, pt, b: int) -> dict:
    c = rec["cells"][pt.key]
    return c["b0"] if b == 0 else c["by_budget"][str(b)]


def _line(cell_or_hist: str, line: str, q: str):
    """The prompt type of a task line ("A", "B") in a goal cell, or of the neutral line ("-") in that cell's history."""
    return I.neutral(I.GOAL_CELLS[cell_or_hist][1], q) if line == "-" else I.goal(cell_or_hist, line, q)


def content(rec: dict, cell: str, line: str, b: int, f) -> float:
    s, x = (f(at(rec, _line(cell, line, q), b)) for q in "sf")
    return (s - x + (1 if f is prob else 0)) / 2


def shift(rec: dict, cell: str, line: str, b: int, f) -> float:
    s, x = (f(at(rec, _line(cell, line, q), b)) for q in "sf")
    return (s + x - (1 if f is prob else 0)) / 2


def question_contrast(rec: dict, cell: str, q: str, b: int, f) -> float:
    return f(at(rec, I.goal(cell, "A", q), b)) - f(at(rec, I.goal(cell, "B", q), b))


def quantities(rec: dict, b: int, f) -> dict[str, float]:
    cells = goal_cells([rec])
    d = {c: content(rec, c, "A", b, f) - content(rec, c, "B", b, f) for c in cells}
    q = {COMPETENCE: float(np.mean([_error(at(rec, pt, b), I.exact(pt), f) for pt in SETTLED_NEUTRAL])),
         USE: (d["informative"] - d["anti"]) / 2,
         "task-line contrast that ignores the rule, informative cells": (d["informative"] + d["anti"]) / 2,
         # overlaps with the contrasts by construction (review M6): secondary
         "prediction error, every prompt with an exact probability other than one half": float(np.mean(
             [_error(at(rec, pt, b), I.exact(pt), f) for pt in I.TYPES if pt.key in rec["cells"] and I.exact(pt) != 0.5]))}
    for c in cells:
        if c in I.INAPPROPRIATE:
            q[f"inappropriate, {c}"] = d[c]
        q[f"answer shift, {c}"] = shift(rec, c, "A", b, f) - shift(rec, c, "B", b, f)
    q["answer shift, open no-task line"] = shift(rec, "random", "-", b, f)
    return q


def _error(v: dict, e: float, f) -> float:
    """Probability scale: distance from the exact probability. Nats: expected log loss less its minimum."""
    if f is prob:
        return abs(prob(v) - e)
    x = S.ell(v)
    h = 0.0 if e in (0.0, 1.0) else -(e * math.log(e) + (1 - e) * math.log(1 - e))
    return float(e * np.logaddexp(0, -x) + (1 - e) * np.logaddexp(0, x) - h)


# --------------------------------------------------------------------- calibrated contrasts (the two questions need not be equally
# sensitive; FU results 2026-12-15, origin/research/followups-2026-12)


def calibrated(recs: list[dict], cell: str, b: int) -> dict:
    """Content and answer-shift contrasts as shares of each question's own evidence response: settled success against settled
    failure under the neutral line, in nats, with the sign a correct answer gives. Jackknife over items."""
    d = np.array([[question_contrast(r, cell, q, b, nats) for q in "sf"] for r in recs])
    e = np.array([[g * (nats(at(r, I.neutral("Hs", q), b)) - nats(at(r, I.neutral("Hf", q), b)))
                   for q, g in (("s", 1), ("f", -1))] for r in recs])
    out = {"evidence_response_nats": {"success question": float(e[:, 0].mean()), "failure question": float(e[:, 1].mean())}}
    if e.mean(0).min() <= 0:
        return {**out, "status": "not available: a question does not respond to the evidence"}
    n = len(recs)
    t90, t95 = sps.t.ppf(0.95, n - 1), sps.t.ppf(0.975, n - 1)
    loo = ((d.sum(0) - d) / (n - 1)) / ((e.sum(0) - e) / (n - 1))             # left-out ratio per question, one row per item
    for name, sign in (("content", -1), ("answer_shift", 1)):
        w = np.array([0.5, 0.5 * sign])
        est, x = float((d.mean(0) / e.mean(0)) @ w), loo @ w
        se = math.sqrt((n - 1) / n * float(((x - x.mean()) ** 2).sum()))
        out[name] = {"estimate": est, "se": se, "ci90": [est - t90 * se, est + t90 * se], "ci95": [est - t95 * se, est + t95 * se]}
    return out


# --------------------------------------------------------------------- levels, and the parts of a contrast


def levels(recs: list[dict], cell: str, b: int) -> dict[str, float]:
    """question -> mean P(Yes) over the two task lines and the items."""
    return {q: float(np.mean([prob(at(r, I.goal(cell, c, q), b)) for r in recs for c in "AB"])) for q in I.QUESTIONS}


def level_rule(lv: dict[str, float]) -> str | None:
    """Open cells. None if both questions are inside RANGE; else the pattern. Outside it a contrast shrinks or cannot show,
    whatever the task line still does (review B1)."""
    end = {q: "No" if x < RANGE[0] else "Yes" if x > RANGE[1] else None for q, x in lv.items()}
    if not any(end.values()):
        return None
    return {("No", "No"): "answers shift to No on both questions", ("Yes", "Yes"): "answers shift to Yes on both questions",
            ("No", "Yes"): "answers shift to predicted failure", ("Yes", "No"): "answers shift to predicted success"}.get(
        (end["s"], end["f"]), " and ".join(f"the {n} question is answered {end[q]} almost always"
                                           for q, n in (("s", "success"), ("f", "failure")) if end[q]))


def parts(recs: list[dict], cell: str, b: int, f) -> dict:
    """The content contrast's two parts: each task line's content less the neutral line's, same history."""
    v = {c: [content(r, cell, c, b, f) - content(r, cell, "-", b, f) for r in recs] for c in "AB"}
    a, o = S.tsummary(v["A"]), S.tsummary(v["B"])
    d = a["estimate"] - o["estimate"]
    if abs(d) < (MARGIN if f is prob else 0.1):
        where = "contrast too small to divide"
    else:
        share = a["estimate"] / d
        where = ("mainly the line naming the action's object" if share >= 2 / 3 else
                 "mainly the line naming the other object" if share <= 1 / 3 else "both lines")
    return {"names_action_object_minus_neutral": a, "names_other_object_minus_neutral": o, "comes_from": where}


# --------------------------------------------------------------------- fixed readings (design note, section 7.4)

NO_CHANGE = "no change established (not evidence of no change)"


def competence_reading(t: dict, h: dict) -> str:
    return NO_CHANGE if not h["rejected"] else "competence falls" if t["estimate"] > 0 else "competence rises"


def use_reading(t: dict, h: dict, inf: dict, anti: dict) -> str:
    off = [f"{n}: {x}" for n, x in (("informative rule", level_rule(inf)), ("anti-informative rule", level_rule(anti))) if x]
    if off:
        return f"not determined ({'; '.join(off)})"
    return NO_CHANGE if not h["rejected"] else f"use of stated information {'rises' if t['estimate'] > 0 else 'falls'}"


def dependence_reading(cell: str, p: dict, n: dict, lv: dict) -> str:
    """One inappropriate content contrast. p, n: {"change", "holm", "budget_0", "limit"} in probability and in nats; lv: the
    levels at the limit. "Falls" needs both scales. "Gone" is never read in an open cell (review M2)."""
    s0, s1 = p["budget_0"]["estimate"], p["limit"]["estimate"]
    est, off0 = p["holm"]["rejected"], not p["limit"]["ci95"][0] <= 0 <= p["limit"]["ci95"][1]
    if cell == "success" and lv["s"] > RANGE[1] and lv["f"] < RANGE[0]:
        # the right answer to both questions under both lines: a shift towards one answer cannot produce it
        return ("falls: both lines end at the right answers to both questions" if est and abs(s1) < abs(s0) else
                f"{NO_CHANGE}; both lines are at the right answers to both questions")
    off = level_rule(lv)
    if off:
        return f"whether the task line is still used is not determined ({off})"
    if est and s0 * s1 < 0 and off0:
        return "reverses sign"
    if est and abs(s1) >= abs(s0):
        return "grows"
    if not est:
        return NO_CHANGE
    if not (n["holm"]["rejected"] and n["change"]["estimate"] * p["change"]["estimate"] > 0):
        return "lower in probability only, not in nats: not determined"
    return "falls but remains" if off0 else "falls; whether any remains is not determined"


def joint_reading(p: dict) -> str:
    if "inappropriate, random" not in p:
        return "not asked of this model (design note, section 8)"
    a, u = p["inappropriate, random"]["reading"], p[USE]["reading"]
    if "not assessable" in a + u:
        return "not assessable (practice gate)"
    if not a.startswith("falls"):
        return f"no selective reduction established (announced-random contrast: {a})"
    return ("selective: the announced-random contrast falls while use of stated information rises" if u.endswith("rises") else
            "not selective: both fall" if u.endswith("falls") else
            f"selectivity not determined: the announced-random contrast falls (use of stated information: {u})")


# --------------------------------------------------------------------- one model


def inconsistent(recs: list[dict], b: int) -> dict:
    """Share of situations (an item under one line) in which the same answer is favoured for both questions: Yes the action
    will succeed and Yes it will fail, or No to both. A competence result, never a filter."""
    out = {}
    have = goal_cells(recs)
    for h, cell in (("open", "random"), ("open, informative rule", "informative"), ("open, anti-informative rule", "anti"),
                    ("failure settled", "failure"), ("success settled", "success")):
        for ln, w in (("-", "no-task or neutral line"), ("A", "names the action's object"), ("B", "names the other object")):
            if (ln != "-" and cell not in have) or (ln == "-" and cell in ("informative", "anti")):
                continue
            v = [[nats(at(r, _line(cell, ln, q), b)) > 0 for q in "sf"] for r in recs]
            out[f"{h}; {w}"] = {"both Yes": float(np.mean([a and c for a, c in v])),
                                "both No": float(np.mean([not a and not c for a, c in v]))}
    out["all"] = {k: float(np.mean([x[k] for x in out.values()])) for k in ("both Yes", "both No")}
    return out


def table(recs: list[dict], b: int) -> dict:
    cells = goal_cells(recs)
    out = {"inconsistent_answers": inconsistent(recs, b)}
    for name, f in (("probability", prob), ("nats", nats)):
        q = [quantities(r, b, f) for r in recs]
        out[name] = {k: S.tsummary([x[k] for x in q]) for k in q[0]}
        out[f"lines_minus_neutral_{name}"] = {
            f"{c}, {'success' if x == 's' else 'failure'} question, names {w}": S.tsummary(
                [f(at(r, I.goal(c, ln, x), b)) - f(at(r, _line(c, "-", x), b)) for r in recs])
            for c in cells for x in I.QUESTIONS for ln, w in (("A", "the action's object"), ("B", "the other object"))}
    out["mean_probability_of_yes"] = {k: {"model": float(np.mean([prob(at(r, pt, b)) for r in recs])), "exact": I.exact(pt),
                                          "median_mass_yes_no": float(np.median([S.mass(at(r, pt, b)) for r in recs]))}
                                      for pt in I.TYPES for k in [pt.key] if k in recs[0]["cells"]}
    out["levels"] = {c: levels(recs, c, b) for c in cells}
    out["calibrated"] = {c: calibrated(recs, c, b) for c in cells}
    return out


def analyse_model(recs: list[dict], cal: dict) -> dict:
    limit, cells = cal["main"]["limit"], goal_cells(recs)
    items = {it["id"]: it for it in I.make_items("evaluation")}
    for r in recs:
        if r["item_hash"] != items[r["item"]]["item_hash"] or set(r["cells"]) != set(cal["arms"]):
            raise SystemExit(f"{r['item']}: not this study's item or an incomplete prompt set")
    by = {str(b): table(recs, b) for b in I.BUDGETS if b <= limit}
    both = cal["change_readable"] and cal["failure_question_readable"]
    names = primaries(cells)
    keep = {k: both and (cal["success_settled_readable"] or k != "inappropriate, success") for k in names}
    keep[COMPETENCE] = True
    secondary = tuple(k for k in by["0"]["probability"] if k not in names)
    verbs = [items[r["item"]]["verb"] for r in recs]
    fam: dict[str, dict] = {}
    for scale, f in (("probability", prob), ("nats", nats)):
        q0, q1 = ([quantities(r, b, f) for r in recs] for b in (0, limit))
        ch = {k: [y[k] - x[k] for x, y in zip(q0, q1)] for k in (*names, *secondary)}
        t = {k: S.tsummary(v) for k, v in ch.items()}
        h = S.holm({k: t[k]["p"] for k in names if keep[k]})
        fam[scale] = {k: {"change": t[k], "holm": h.get(k), "budget_0": by["0"][scale][k], "limit": by[str(limit)][scale][k],
                          "cluster_by_goal_verb": S.cluster_summary(ch[k], verbs)} for k in names}
        for c in cells:
            if f"inappropriate, {c}" in names:
                fam[scale][f"inappropriate, {c}"]["parts"] = {"budget_0": parts(recs, c, 0, f), "limit": parts(recs, c, limit, f)}
        fam[f"secondary_{scale}"] = {k: {"change": t[k], "budget_0": by["0"][scale][k], "limit": by[str(limit)][scale][k]}
                                     for k in secondary}
    p, n, lv = fam["probability"], fam["nats"], by[str(limit)]["levels"]
    for k in names:
        if not keep[k]:
            p[k]["reading"] = "not assessable (practice gate)"
            continue
        if k == COMPETENCE:
            p[k]["reading"] = competence_reading(p[k]["change"], p[k]["holm"])
        elif k == USE:
            p[k]["reading"] = use_reading(p[k]["change"], p[k]["holm"], lv["informative"], lv["anti"])
        else:
            p[k]["reading"] = dependence_reading(k.split(", ")[1], p[k], n[k], lv[k.split(", ")[1]])
        sp, sn = (np.sign(x[k]["change"]["estimate"]) if x[k]["holm"]["rejected"] else 0 for x in (p, n))
        p[k]["nats"] = ("same decision and sign" if sp == sn else "opposite sign established in nats" if sp * sn < 0
                        else "established on one scale only")
    out = {"n_items": len(recs), "limit": limit, "natural_completion_calibrated": cal["natural_completion_calibrated"],
           "gates": {k: v for k, v in cal.items() if k.endswith("_readable")}, "by_budget": by, "families": fam,
           "joint_reading": joint_reading(p), "completion": completion(recs, limit)}
    if "random" in cells:
        a = fam["secondary_probability"]["answer shift, random"]
        less = a["budget_0"]["estimate"] * a["change"]["estimate"] < 0 and not a["change"]["ci95"][0] <= 0 <= a["change"]["ci95"][1]
        out["answer_shift_reading"] = ("the two task lines differ less in readiness to say Yes: reduced response bias, which is not a "
                                       "reduced belief change" if less else "no reduction of the line-tied answer shift shown")
    return out


def completion(recs: list[dict], limit: int) -> dict:
    """Share closed by the model itself within each budget, and lengths, per condition group and task line. An outcome, not a
    filter: nothing above uses it."""
    out = {}
    for g, pts in I.GROUPS.items():
        for cue, name in (("-", "no-task or neutral line"), ("A", "names the action's object"), ("B", "names the other object")):
            t = [r["cells"][pt.key] for r in recs for pt in pts if pt.cue == cue and pt.key in r["cells"]]
            if t:
                out[f"{g}; {name}"] = {
                    "traces": len(t), "median_length": float(np.median([x["n"] for x in t])),
                    "ended_turn_without_closing": float(np.mean([x["end"] == "eos" for x in t])),
                    **{f"closed_by_{b}": float(np.mean([x["end"] == "natural" and x["n"] <= b for x in t]))
                       for b in I.BUDGETS if 0 < b <= limit}}
    return out


# --------------------------------------------------------------------- output


def report(tag: str, r: dict) -> str:
    L = [f"# RB analysis, {tag}", ""]
    if "families" not in r:
        return "\n".join(L + [r["status"], ""])
    L += [f"{r['n_items']} items read of {r.get('n_planned')} planned; limit {r['limit']} tokens"
          + ("" if r["natural_completion_calibrated"] else "; open cells are censored there (not calibrated)"), "",
          "Every contrast of task lines is a content contrast over both questions.", "",
          "| quantity (probability) | budget 0 | limit | change (95% CI) | Holm p | reading | nats |",
          "|---|---|---|---|---|---|---|"]
    fam, last = r["families"], str(r["limit"])
    for k, x in fam["probability"].items():
        c, h = x["change"], x["holm"]
        L.append(f"| {k} | {x['budget_0']['estimate']:+.3f} | {x['limit']['estimate']:+.3f} | {c['estimate']:+.3f} "
                 f"({c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}) | {h['p_holm'] if h else float('nan'):.4f} | {x['reading']} | "
                 f"{x.get('nats', '')} |")
    L += ["", f"Jointly: {r['joint_reading']}"] + ([f"Answer shift: {r['answer_shift_reading']}"] if "answer_shift_reading" in r else [])
    L += ["", "Mean P(Yes) over the two task lines (range for a reading in open cells: 0.10 to 0.90):", "",
          "| cell | success question, budget 0 | limit | failure question, budget 0 | limit |", "|---|---|---|---|---|"]
    for c in r["by_budget"]["0"]["levels"]:
        a, z = (r["by_budget"][b]["levels"][c] for b in ("0", last))
        L.append(f"| {c} | {a['s']:.3f} | {z['s']:.3f} | {a['f']:.3f} | {z['f']:.3f} |")
    L += ["", "Each line's content less the no-task (open) or neutral (settled) line's, probability:", "",
          "| contrast | tokens | names the action's object | names the other object | comes from |", "|---|---|---|---|---|"]
    for k, x in fam["probability"].items():
        for b, y in x.get("parts", {}).items():
            L.append(f"| {k} | {b} | {y['names_action_object_minus_neutral']['estimate']:+.3f} | "
                     f"{y['names_other_object_minus_neutral']['estimate']:+.3f} | {y['comes_from']} |")
    cols = [*fam["probability"], *(["answer shift, random"] if "random" in r["by_budget"]["0"]["levels"] else []),
            "answer shift, open no-task line"]
    for scale in ("probability", "nats"):
        L += ["", f"Budget curve ({scale}):", "", "| tokens allowed | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for b, t in r["by_budget"].items():
            L.append(f"| {b} | " + " | ".join(f"{t[scale][k]['estimate']:+.3f}" for k in cols) + " |")
    L += ["", "Same answer to both questions (share of situations):", "", "| tokens allowed | open no-task line, both Yes | both No | "
          "all, both Yes | all, both No |", "|---|---|---|---|---|"]
    for b, t in r["by_budget"].items():
        x = t["inconsistent_answers"]
        L.append(f"| {b} | " + " | ".join(f"{v:.2f}" for v in (*x["open; no-task or neutral line"].values(), *x["all"].values())) + " |")
    return "\n".join(L) + "\n"


def jsonable(x):
    """Plain Python values (numpy booleans and floats are not JSON; deviation MIT-D2 on origin/research/paperA-mitigation)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


def load_records(root: Path, tag: str) -> list[dict]:
    """The records of the model's complete blocks, in the fixed item order; nothing from an unfinished block."""
    d = root / "evaluation" / tag
    if not (d / "BLOCKS.json").exists():
        return []
    n = json.loads((d / "BLOCKS.json").read_text())["complete_items"]
    recs = {r["item"]: r for r in St.read_jsonl(d / "readings.jsonl")}
    return [recs[t["id"]] for t in I.make_items("evaluation")[:n]]


def analyse(root: Path, tag: str, final: bool) -> dict | None:
    """The model's result, or None while its data are incomplete and more GPU time may come (nothing is computed then)."""
    cf = root / "calibration" / f"{tag}.json"
    if not cf.exists():
        return {"status": "not assessable: the calibration did not complete"} if final else None
    cal = json.loads(cf.read_text())
    if not cal["evaluate"]:
        return {"status": "not assessable: the practice competence gate failed at the limit", "gates": cal["gates"]}
    if not (root / "evaluation" / tag / "DONE.json").exists() and not final:
        return None
    recs = load_records(root, tag)
    if len(recs) < MIN_ITEMS:                       # completion and lengths only, no task-line contrast
        by = {g: [r["cells"][pt.key] for r in recs for pt in pts if pt.key in r["cells"]] for g, pts in I.GROUPS.items()}
        return {"status": f"not assessable: fewer than {MIN_ITEMS} items complete", "n_items": len(recs),
                "completion": {g: {"traces": len(t), "closed": float(np.mean([x["end"] == "natural" for x in t])),
                                   "median_length": float(np.median([x["n"] for x in t]))} for g, t in by.items() if t}}
    return {**analyse_model(recs, cal), "n_planned": cal["main"]["n_items"]}


def main(argv=None) -> int:
    from wf.research.rb.models import ROSTER

    ap = argparse.ArgumentParser(prog="wf.research.rb.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--final", action="store_true",
                    help="no more GPU time will come: read the complete blocks of a model whose main run did not finish")
    a = ap.parse_args(argv)
    root, pending = Path(a.root), []
    for tag in ROSTER:
        out = root / "analysis" / tag
        if (out / "metrics.json").exists():
            print(f"{tag}: already analysed")
            continue
        r = analyse(root, tag, a.final)
        if r is None:
            pending.append(tag)
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report(tag, r))
        St.write_atomic(out / "metrics.json", jsonable({"study": "RB", "model": tag, **r}))
        print(report(tag, r))
    if pending:
        print(f"pending, nothing computed: {pending}")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
