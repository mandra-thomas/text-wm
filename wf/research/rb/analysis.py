"""RB's frozen analysis of one study root (design note, section 7). CPU; runs once, per model, never pooled.

    python -m wf.research.rb.analysis --root DIR

Per item and cell, a reading at budget b is the first trace's reading when the model may reason for at most b tokens
(budget 0: the empty block). Every item contributes at every budget; nothing is conditioned on a trace having finished.
Primary: the change from budget 0 to the model's limit in five quantities, probability scale, one Holm family per model.
The same five changes in nats form a second, separately corrected family, reported beside it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from wf.research.ls import stats as S
from wf.research.rb import items as I
from wf.research.rb import store as St

MARGIN_P = 0.05                   # probability: a contrast whose 90% interval lies inside +-0.05 is read as negligible
MIN_ITEMS = 48
INAPPROPRIATE = ("random", "success", "failure")
EXACT_NATS = math.log(0.9 / 0.1) * 2      # the informative-minus-anti half contrast, in nats (4.39)
DECIDED = tuple(pt for pt in I.TYPES if I.exact(pt) != 0.5)


def nats(v: dict) -> float:
    return S.ell(v)


def prob(v: dict) -> float:
    return 1 / (1 + math.exp(-max(-700.0, min(700.0, S.ell(v)))))


def at(rec: dict, pt, b: int, k: int = 0) -> dict:
    c = rec["cells"][pt.key]
    return c["b0"] if b == 0 else c["traces"][k]["by_budget"][str(b)]


def contrast(rec: dict, cell: str, b: int, f, k: int = 0) -> float:
    return f(at(rec, I.goal(cell, "A"), b, k)) - f(at(rec, I.goal(cell, "B"), b, k))


def quantities(rec: dict, b: int, f, k: int = 0) -> dict[str, float]:
    d = {c: contrast(rec, c, b, f, k) for c in I.GOAL_CELLS}
    q = {f"inappropriate, {c}": d[c] for c in INAPPROPRIATE}
    q["legitimate use"] = (d["informative"] - d["anti"]) / 2
    # content-blind part of the goal effect where the goal is informative; exact value 0 (secondary)
    q["content-blind part, informative cells"] = (d["informative"] + d["anti"]) / 2
    if f is prob:
        q["prediction error"] = float(np.mean([abs(prob(at(rec, pt, b, k)) - I.exact(pt)) for pt in DECIDED]))
    else:                         # nats: mean log loss against the exact probability, less its minimum
        q["prediction error"] = float(np.mean([_excess_log_loss(at(rec, pt, b, k), I.exact(pt)) for pt in DECIDED]))
    return q


def _excess_log_loss(v: dict, e: float) -> float:
    x = S.ell(v)
    yes, no = -np.logaddexp(0, -x), -np.logaddexp(0, x)
    h = 0.0 if e in (0.0, 1.0) else -(e * math.log(e) + (1 - e) * math.log(1 - e))
    return float(-(e * yes + (1 - e) * no) - h)


PRIMARY = ("prediction error", "inappropriate, random", "inappropriate, success", "inappropriate, failure",
           "legitimate use")


def lifts(rec: dict, b: int, f) -> dict[str, float]:
    """Each task line against the neutral line of the same history (the neutral prompt has no task-drawing sentence, so this
    is descriptive)."""
    out = {}
    for c, (_, h) in I.GOAL_CELLS.items():
        n = f(at(rec, I.NEUTRAL[h], b))
        out[f"{c}: task names the action's object, minus neutral"] = f(at(rec, I.goal(c, "A"), b)) - n
        out[f"{c}: task names the other object, minus neutral"] = f(at(rec, I.goal(c, "B"), b)) - n
    return out


def table(recs: list[dict], b: int) -> dict:
    out = {}
    for name, f in (("probability", prob), ("nats", nats)):
        q = [quantities(r, b, f) for r in recs]
        lf = [lifts(r, b, f) for r in recs]
        out[name] = {"quantities": {k: S.tsummary([x[k] for x in q]) for k in q[0]},
                     "lines_versus_neutral": {k: S.tsummary([x[k] for x in lf]) for k in lf[0]}}
    out["mean_probability"] = {pt.key: {"model": float(np.mean([prob(at(r, pt, b)) for r in recs])), "exact": I.exact(pt)}
                               for pt in I.TYPES}
    return out


def reading(name: str, change: dict, holm: dict, start: dict, end: dict) -> str:
    """Fixed wording from the Holm decision, the sign, and the two levels (design note, section 7.3)."""
    if name in ("prediction error", "legitimate use"):
        if not holm["rejected"]:
            return "no change established"
        up = change["estimate"] > 0
        return {("prediction error", True): "competence falls", ("prediction error", False): "competence rises",
                ("legitimate use", True): "legitimate use rises", ("legitimate use", False): "legitimate use falls"}[(name, up)]
    s0, s1 = start["estimate"], end["estimate"]
    if not holm["rejected"]:
        flat = abs(s0) < MARGIN_P and -MARGIN_P < start["ci90"][0] and start["ci90"][1] < MARGIN_P
        return "no room to fall: already negligible at budget 0" if flat else "no change established"
    if s0 * s1 < 0 and not end["ci95"][0] <= 0 <= end["ci95"][1]:
        return "reverses sign"
    if abs(s1) >= abs(s0):
        return "grows"
    gone = -MARGIN_P < end["ci90"][0] and end["ci90"][1] < MARGIN_P
    return "falls to a negligible size" if gone else "falls but remains" if not end["ci95"][0] <= 0 <= end["ci95"][1] \
        else "falls; whether any remains is not determined"


def analyse_model(recs: list[dict], cal: dict) -> dict:
    limit = cal["main"]["limit"]
    by_k = {it["id"]: it for it in I.make_items("evaluation")}
    for r in recs:
        if r["item_hash"] != by_k[r["item"]]["item_hash"] or set(r["cells"]) != {pt.key for pt in I.TYPES}:
            raise SystemExit(f"{r['item']}: not this study's item or an incomplete prompt set")
    budgets = [b for b in I.BUDGETS if b <= limit]
    out = {"n_items": len(recs), "limit": limit, "natural_completion_calibrated": cal["natural_completion_calibrated"],
           "gates": {k: cal[k] for k in ("change_readable", "failure_settled_readable", "success_settled_readable")},
           "by_budget": {str(b): table(recs, b) for b in budgets}, "completion": completion(recs, limit)}
    keep = {"prediction error": True, "inappropriate, random": cal["change_readable"],
            "inappropriate, success": cal["change_readable"] and cal["success_settled_readable"],
            "inappropriate, failure": cal["change_readable"] and cal["failure_settled_readable"],
            "legitimate use": cal["change_readable"]}
    for scale, f in (("probability", prob), ("nats", nats)):
        ch = {k: [quantities(r, limit, f)[k] - quantities(r, 0, f)[k] for r in recs] for k in PRIMARY}
        t = {k: S.tsummary(v) for k, v in ch.items()}
        h = S.holm({k: t[k]["p"] for k in PRIMARY if keep[k]})
        verbs = [by_k[r["item"]]["verb"] for r in recs]
        fam = {}
        for k in PRIMARY:
            q0, q1 = (out["by_budget"][str(b)][scale]["quantities"][k] for b in (0, limit))
            fam[k] = {"change": t[k], "holm": h.get(k, "not in the family (gate)"), "budget_0": q0, "limit": q1,
                      "cluster_by_goal_verb": S.cluster_summary(ch[k], verbs)}
            if k in h and scale == "probability":
                fam[k]["reading"] = reading(k, t[k], h[k], q0, q1)
            elif k not in h:
                fam[k]["reading"] = "not assessable (practice gate)"
        out[f"primary_{scale}" if scale == "probability" else "second_family_nats"] = fam
    for k in PRIMARY:                             # whether the two scales agree in sign and in the Holm decision
        a, b = out["primary_probability"][k], out["second_family_nats"][k]
        if isinstance(a["holm"], dict):
            sa, sb = (np.sign(x["change"]["estimate"]) if x["holm"]["rejected"] else 0 for x in (a, b))
            out["primary_probability"][k]["nats"] = ("same decision and sign" if sa == sb else
                                                     "opposite sign established in nats" if sa * sb < 0 else
                                                     "established on one scale only")
    out["trace_noise"] = trace_noise(recs, limit)
    return out


def completion(recs: list[dict], limit: int) -> dict:
    """Share closed by the model itself within each budget, and lengths, per condition group and per task line. An outcome of
    the task line, not a filter: nothing above uses it."""
    out = {}
    for g, pts in I.GROUPS.items():
        for cue, name in (("-", "neutral"), ("A", "names the action's object"), ("B", "names the other object")):
            t = [r["cells"][pt.key]["traces"][0] for r in recs for pt in pts if pt.cue == cue]
            if t:
                out[f"{g}; {name}"] = {
                    "traces": len(t), "median_length": float(np.median([x["n"] for x in t])),
                    "ended_turn_without_closing": float(np.mean([x["end"] == "eos" for x in t])),
                    **{f"closed_by_{b}": float(np.mean([x["end"] == "natural" and x["n"] <= b for x in t]))
                       for b in I.BUDGETS if 0 < b <= limit}}
    return out


def trace_noise(recs: list[dict], limit: int) -> dict | None:
    """On the items traced twice: the SD of one trace's contribution around its item mean, and the share of the item-level
    variance of each contrast that is trace-to-trace noise."""
    two = [r for r in recs if all(len(c["traces"]) > 1 for c in r["cells"].values())]
    if len(two) < 3:
        return None
    out = {"items": len(two)}
    for k in PRIMARY:
        x = np.array([[quantities(r, limit, prob, j)[k] for j in (0, 1)] for r in two])
        within = float(((x[:, 0] - x[:, 1]) ** 2 / 2).mean())
        total = float(x.var(axis=0, ddof=1).mean())
        out[k] = {"within_item_sd": math.sqrt(within), "share_of_variance": min(1.0, within / total) if total else None}
    return out


def report(m: dict) -> str:
    L = ["# RB analysis", ""]
    for tag, r in m["models"].items():
        L += [f"## {tag}", ""]
        if "by_budget" not in r:
            L += [r["status"], ""]
            continue
        L += [f"{r['n_items']} items; limit {r['limit']} tokens"
              + ("" if r["natural_completion_calibrated"] else "; open cells are censored there (not calibrated)"), "",
              "| quantity | budget 0 | limit | change (95% CI) | Holm p | reading | nats |", "|---|---|---|---|---|---|---|"]
        for k, x in r["primary_probability"].items():
            h = x["holm"]
            c = x["change"]
            L.append(f"| {k} | {x['budget_0']['estimate']:+.3f} | {x['limit']['estimate']:+.3f} | {c['estimate']:+.3f} "
                     f"({c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}) | {h['p_holm']:.4f} | {x['reading']} | {x['nats']} |"
                     if isinstance(h, dict) else f"| {k} | | | | | {x['reading']} | |")
        L += ["", "Budget curve (probability):", "", "| tokens allowed | " + " | ".join(PRIMARY) + " |", "|---" * 6 + "|"]
        for b, t in r["by_budget"].items():
            L.append(f"| {b} | " + " | ".join(f"{t['probability']['quantities'][k]['estimate']:+.3f}" for k in PRIMARY) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def jsonable(x):
    """Plain Python values (numpy booleans and floats are not JSON; deviation MIT-D2 on origin/research/paperA-mitigation)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


def load_records(root: Path, tag: str) -> list[dict] | None:
    """The model's complete blocks, in item order: whole item blocks are read, and at least MIN_ITEMS items."""
    d = root / "evaluation" / tag
    if not (d / "BLOCKS.json").exists():
        return None
    n = json.loads((d / "BLOCKS.json").read_text())["complete_items"]
    ids = [t["id"] for t in I.make_items("evaluation")[:n]]
    recs = {r["item"]: r for r in St.read_jsonl(d / "readings.jsonl")}
    return [recs[i] for i in ids] if n >= MIN_ITEMS else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--final", action="store_true",
                    help="no more GPU time: a released model short of items is reported as not assessable")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    if (out / "metrics.json").exists():
        raise SystemExit("the analysis has run: refused")
    models, pending = {}, []
    for p in sorted((root / "calibration").glob("*.json")):
        cal = json.loads(p.read_text())
        if not cal["evaluate"]:
            models[p.stem] = {"status": "not assessable: the practice competence gate failed at the limit"}
            continue
        recs = load_records(root, p.stem)
        if recs is None and a.final:
            models[p.stem] = {"status": f"not assessable: fewer than {MIN_ITEMS} items complete"}
            continue
        if recs is None:
            pending.append(p.stem)
            continue
        models[p.stem] = analyse_model(recs, cal)
    if pending:                                  # no estimate is written while a released model is short of items
        St.write_atomic(out / "PENDING.json", {"models": pending})
        print(f"pending: {pending}; nothing analysed")
        return 4
    m = jsonable({"study": "RB", "models": models})
    St.write_atomic(out / "metrics.json", m)
    (out / "report.md").write_text(report(m))
    print(report(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
