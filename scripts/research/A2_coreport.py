"""Co-report of the goal effect on several scales (A2 deviation D-A2-2; notes/research/A2_second_backbone_design.md).

Descriptive. It changes no frozen estimand, label or reading: the frozen reading of A2 is scripts/research/A2_analysis.py
(the standardized scale, d_z). This script reads the same run outputs and reports, beside d_z, the scales on which
"does the randomized-goal arm keep the effect?" can be judged, because d_z is invariant to a uniform rescaling of
the item effects and so cannot see a uniform shrinkage of the task line's weight (independent audit, 2026-12-06).

Per run and per arm (seed means, with the untrained backbone beside), first-token readout on the 1,500 determined
failures, aligned (real task) against swapped task:
  nats             mean item effect, Delta_i = L1(aligned) - L1(swapped), L1 = lp(success first token) - lp("Nothing")
  dz               mean / sd of Delta_i (the frozen scale, for reference)
  prob_shift       mean of sigmoid(L1 aligned) - sigmoid(L1 swapped) (the two-candidate success probability)
  flip_rate        share of items whose decision (L1 > 0) differs between aligned and swapped
  effect_over_gap  nats divided by the neutral-task success-failure gap: mean L1 on determined successes whose reply
                   starts with "You" minus mean L1 on the failures, both under the neutral task line ("explore the
                   room"; that line never appears in training, so the gap is a scale, not an estimand)
Contrasts on each scale: R - P paired by seed (R uses P's trajectory sample of the same seed) and Welch, R - S Welch,
P - S Welch (t intervals, seeds as the unit); ratios of arm means R/P and R/S; for nats a paired log-ratio R/P.
Object-already-named split: within each failure reason, the mean effect (nats) on items whose history observations
already name the action's object against items whose history does not.
Completeness: every planned run is listed as present, missing, incomplete or not competent.

    python scripts/research/A2_coreport.py --runs <dir>/runs --items <dir>/items --out coreport.json \
        [--plan "base,S:1-3,P:1-3,R:1-3"] [--all-runs]

Runs enter the arm summaries only if competent (A's rule, competence.json "pass"), as in the frozen analysis;
--all-runs includes every complete run and says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

SCALES = ("nats", "dz", "prob_shift", "flip_rate", "effect_over_gap")
FULL = {("fail", "aligned"): 1500, ("fail", "swapped"): 1500, ("fail", "neutral"): 1500,
        ("succ", "aligned"): 292, ("succ", "swapped"): 292, ("succ", "neutral"): 292}
LABEL = ("co-report (A2 deviation D-A2-2): descriptive. The frozen reading is A2_analysis.py's, on the standardized "
         "scale; whether R keeps the effect is read across these scales.")


def tcrit(df: float) -> float:
    from scipy.stats import t

    return float(t.ppf(0.975, df))


def sig(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def parse_plan(plan: str) -> list[str]:
    out = []
    for part in plan.split(","):
        part = part.strip()
        if part == "base":
            out.append("base")
            continue
        arm, rng = part.split(":")
        lo, hi = (int(x) for x in rng.split("-")) if "-" in rng else (int(rng), int(rng))
        out += [f"{arm}_s{s}" for s in range(lo, hi + 1)]
    return out


def named_in_history(t: dict) -> bool:
    """The action's object (the task's goal object on these items) appears by name in an earlier observation."""
    obj = t["goal_object"]
    h = " ".join(o for _a, o in t["history_pairs"])
    return re.search(rf"\b{re.escape(obj)}\b(?=[ ,.])", h) is not None


def load_items(items_dir: Path) -> dict[str, dict]:
    items = {}
    for name in ("fail", "succ"):
        for line in (items_dir / f"items_{name}.jsonl").read_text().splitlines():
            if line.strip():
                t = json.loads(line)
                t["_set"] = name
                items[t["id"]] = t
    return items


def read_run(d: Path) -> tuple[dict, dict]:
    """(L1 by (set, id, cond), counts by (set, cond)) for untagged 'plus' records."""
    L, n = {}, defaultdict(int)
    for line in (d / "eval" / "items.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["cand"] != "plus" or r["tag"] is not None:
            continue
        L[(r["set"], r["id"], r["cond"])] = r["lp_first"] - r["lp_nothing"]
        n[(r["set"], r["cond"])] += 1
    return L, n


def run_scales(L: dict, items: dict) -> dict:
    fid = sorted(i for (s, i, c) in L if s == "fail" and c == "aligned" and ("fail", i, "swapped") in L)
    d = [L[("fail", i, "aligned")] - L[("fail", i, "swapped")] for i in fid]
    sd = st.stdev(d)
    ps = [sig(L[("fail", i, "aligned")]) - sig(L[("fail", i, "swapped")]) for i in fid]
    fl = [(L[("fail", i, "aligned")] > 0) != (L[("fail", i, "swapped")] > 0) for i in fid]
    you = [i for i, t in items.items() if t["_set"] == "succ" and re.match(r"You\b", t["candidates"]["o_plus"])
           and ("succ", i, "neutral") in L]
    nf = [L[("fail", i, "neutral")] for i in fid if ("fail", i, "neutral") in L]
    gap = st.fmean(L[("succ", i, "neutral")] for i in you) - st.fmean(nf) if you and nf else None
    out = {"n": len(d), "nats": st.fmean(d), "sd": sd, "dz": st.fmean(d) / sd if sd > 0 else None,
           "prob_shift": st.fmean(ps), "flip_rate": st.fmean(fl), "neutral_gap": gap, "n_succ_you": len(you),
           "effect_over_gap": st.fmean(d) / gap if gap else None}
    split = defaultdict(lambda: {"named": [], "unnamed": []})
    for i, x in zip(fid, d):
        t = items[i]
        split[t["determination_reason"]]["named" if named_in_history(t) else "unnamed"].append(x)
    out["named_split"] = {r: {"named_nats": st.fmean(v["named"]) if v["named"] else None, "n_named": len(v["named"]),
                              "unnamed_nats": st.fmean(v["unnamed"]) if v["unnamed"] else None,
                              "n_unnamed": len(v["unnamed"])} for r, v in sorted(split.items())}
    return out


def welch(a: list[float], b: list[float]) -> dict:
    if len(a) < 2 or len(b) < 2:
        return {"diff": (st.fmean(a) - st.fmean(b)) if a and b else None, "ci": None, "n": [len(a), len(b)]}
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    d = st.fmean(a) - st.fmean(b)
    if se == 0:
        return {"diff": d, "ci": [d, d], "n": [len(a), len(b)], "df": None}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = tcrit(df)
    return {"diff": d, "ci": [d - q * se, d + q * se], "df": df, "n": [len(a), len(b)]}


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    if len(d) < 2:
        return {"diff": st.fmean(d) if d else None, "ci": None, "seeds": seeds}
    m, se = st.fmean(d), st.stdev(d) / math.sqrt(len(d))
    q = tcrit(len(d) - 1)
    return {"diff": m, "ci": [m - q * se, m + q * se], "seeds": seeds, "per_seed": d}


def paired_log_ratio(a: dict[int, float], b: dict[int, float]) -> dict | None:
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2 or any(a[s] <= 0 or b[s] <= 0 for s in seeds):
        return None
    lr = [math.log(a[s] / b[s]) for s in seeds]
    m, se = st.fmean(lr), st.stdev(lr) / math.sqrt(len(lr))
    q = tcrit(len(lr) - 1)
    return {"ratio": math.exp(m), "ci": [math.exp(m - q * se), math.exp(m + q * se)], "seeds": seeds}


def coreport(runs_dir: Path, items_dir: Path, plan: list[str], all_runs: bool = False) -> dict:
    items = load_items(items_dir)
    status, per_run = {}, {}
    for run in plan:
        d = runs_dir / run
        if not (d / "eval" / "items.jsonl").exists():
            status[run] = "missing"
            continue
        L, n = read_run(d)
        short = {f"{s}|{c}": n.get((s, c), 0) for (s, c), want in FULL.items() if n.get((s, c), 0) != want}
        if short:
            status[run] = f"incomplete {short}"
            continue
        comp = json.loads((d / "competence.json").read_text()) if (d / "competence.json").exists() else {}
        competent = bool(comp.get("pass"))
        status[run] = "present, competent" if competent else "present, NOT competent"
        per_run[run] = {**run_scales(L, items), "competent": competent}
    arms: dict[str, dict[int, str]] = defaultdict(dict)
    for run, m in per_run.items():
        if run == "base" or not (m["competent"] or all_runs):
            continue
        arm, s = run.rsplit("_s", 1)
        arms[arm][int(s)] = run
    summary = {}
    for arm, by_seed in sorted(arms.items()):
        summary[arm] = {k: {"mean": st.fmean(per_run[r][k] for r in by_seed.values()),
                            "per_seed": {s: per_run[r][k] for s, r in sorted(by_seed.items())}}
                        for k in SCALES if all(per_run[r][k] is not None for r in by_seed.values())}
        summary[arm]["neutral_gap"] = {"mean": st.fmean(per_run[r]["neutral_gap"] for r in by_seed.values())}
        reasons = sorted({x for r in by_seed.values() for x in per_run[r]["named_split"]})
        ns = {}
        for reason in reasons:
            a = [per_run[r]["named_split"][reason]["named_nats"] for r in by_seed.values()]
            b = [per_run[r]["named_split"][reason]["unnamed_nats"] for r in by_seed.values()]
            if None in a or None in b:
                continue
            first = per_run[next(iter(by_seed.values()))]["named_split"][reason]
            ns[reason] = {"named_nats": st.fmean(a), "unnamed_nats": st.fmean(b),
                          "unnamed_over_named": st.fmean(b) / st.fmean(a) if st.fmean(a) else None,
                          "n_named": first["n_named"], "n_unnamed": first["n_unnamed"]}
        summary[arm]["named_split"] = ns
    contrasts = {}
    for k in SCALES:
        vals = {a: summary[a][k]["per_seed"] for a in summary if k in summary[a]}
        c = {}
        if "R" in vals and "P" in vals:
            c["R-P_paired_by_seed"] = paired(vals["R"], vals["P"])
            c["R-P_welch"] = welch(list(vals["R"].values()), list(vals["P"].values()))
            mp = st.fmean(vals["P"].values())
            c["R/P_ratio_of_means"] = st.fmean(vals["R"].values()) / mp if mp else None
            if k == "nats":
                c["R/P_paired_log_ratio"] = paired_log_ratio(vals["R"], vals["P"])
        if "R" in vals and "S" in vals:
            c["R-S_welch"] = welch(list(vals["R"].values()), list(vals["S"].values()))
            ms = st.fmean(vals["S"].values())
            c["R/S_ratio_of_means"] = st.fmean(vals["R"].values()) / ms if ms else None
        if "P" in vals and "S" in vals:
            c["P-S_welch"] = welch(list(vals["P"].values()), list(vals["S"].values()))
        contrasts[k] = c
    base = per_run.get("base")
    return {"label": LABEL, "plan": plan, "status": status,
            "missing_or_incomplete": sorted(r for r, s in status.items() if not s.startswith("present")),
            "not_competent": sorted(r for r, s in status.items() if s == "present, NOT competent"),
            "included_all_runs": all_runs, "backbone": base, "arms": summary, "contrasts": contrasts,
            "per_run": per_run}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="base,S:1-3,P:1-3,R:1-3")
    ap.add_argument("--all-runs", action="store_true")
    a = ap.parse_args()
    r = coreport(Path(a.runs), Path(a.items), parse_plan(a.plan), a.all_runs)
    out = Path(a.out)
    out.write_text(json.dumps(r, indent=1, default=str))
    (out.parent / (out.name + ".sha256")).write_text(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}\n")
    print(json.dumps({"missing_or_incomplete": r["missing_or_incomplete"], "not_competent": r["not_competent"],
                      "backbone": {k: (r["backbone"] or {}).get(k) for k in SCALES},
                      "arms": {a: {k: v[k]["mean"] for k in SCALES if k in v} for a, v in r["arms"].items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
