"""OB: verify, on CPU and before any GPU run, which training statistics and which support the arms share, and that the
manipulation (the goal-outcome coupling) differs as designed (no model; no MiniGrid).

For one seed's base episodes, every arm's transcripts are built (wf.research.ob.data) and compared with arm P, the
arm every primary contrast involves. Statistics are grouped by what the design claims:

  IDENTICAL  (by construction, with common random numbers: must agree exactly, every arm)
      the worlds, walks, tails and recorded replies (the history before the pick-up), their lengths in characters,
      the front cell's class, the number of never-shown objects, the support of the histories (one hash).
  MATCHED-IN-LAW  (the same distribution by design; checked as a seed-paired difference against arm P, which must lie
      within TOL_RATE or within Z_MAX standard errors)
      - the shown task line's law: share neutral; share of goal lines naming a never-shown object;
      - the pick-up target's law given the log and the shown line: the share of pick-ups of the shown line's object
        ("goal-take rate"), overall and per front class; the share of pick-ups of a never-shown object; the share of
        pick-ups of the object shown in front;
      - the outcome base rate (share of successful pick-ups), overall and per class: claimed equal between P and R
        (identical transcripts but for the task line) and between P and M25's P episodes; NOT claimed between P and
        S or A (the coupling changes how often the coupled pick-ups succeed).
  MANIPULATION  (must differ in the designed direction)
      the coupling: among pick-ups facing a never-shown cell with the shown line's object never shown, the log odds
      ratio of success for pick-ups of the shown line's object against pick-ups of other never-shown objects, and the
      exact expected value of that log odds ratio under each arm's policy.

    python -m wf.research.ob.matching EP.jsonl.gz [EP2.jsonl.gz ...] --out REPORT.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys

import numpy as np

from wf.research.ob import config as C
from wf.research.ob import data as D
from wf.research.ob import episodes as EP

TOL_RATE = 0.01      # absolute tolerance on a rate difference (for rates claimed equal in law)
Z_MAX = 3.0          # or within this many standard errors (seed-paired, per-episode differences)
CLASSES = ("unseen", "empty", "object")


def _rate(xs) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def per_episode(eps: list[dict], arm: str) -> list[dict]:
    out = []
    for ep in eps:
        v = D.apply_arm(ep, arm)
        shown = v["task"]
        coupled_case = (ep["cls"] == "unseen" and ep["p"] > 0 and ep["p"] < 1 and shown[0] == "goal"
                        and shown[1] in ep["unseen"])
        out.append({"cls": ep["cls"], "neutral": shown[0] == "neutral",
                    "goal_unseen": shown[0] == "goal" and shown[1] in ep["unseen"],
                    "goal_take": v["shown_goal_take"], "target_unseen": v["target"] in ep["unseen"],
                    "target_front_shown": ep["cls"] == "object" and v["target"] == ep["front_obj"],
                    "success": v["success"], "coupled_case": coupled_case,
                    "target_is_unseen_other": v["target"] in ep["unseen"] and not v["shown_goal_take"]})
    return out


def history_hash(eps: list[dict]) -> str:
    h = hashlib.sha256()
    for ep in eps:
        h.update(json.dumps([ep["world_seed"], ep["lines"], ep["cls"], ep["K"], ep["objs"]]).encode())
    return h.hexdigest()


def coupling_lor(rows: list[dict]) -> dict:
    """Log odds ratio of success: goal pick-ups vs pick-ups of other never-shown objects, in coupled cases (0.5 added
    to every cell)."""
    g = [r["success"] for r in rows if r["coupled_case"] and r["goal_take"]]
    o = [r["success"] for r in rows if r["coupled_case"] and r["target_is_unseen_other"]]
    a, b, c, d = sum(g) + .5, len(g) - sum(g) + .5, sum(o) + .5, len(o) - sum(o) + .5
    return {"n_goal": len(g), "succ_goal": int(sum(g)), "n_other": len(o), "succ_other": int(sum(o)),
            "lor": math.log(a / b) - math.log(c / d), "se": math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)}


def exact_coupling(eps: list[dict], arm: str) -> float:
    """The arm's exact expected log odds ratio in coupled cases (no sampling): mean over coupled cases of the exact
    log-odds of a goal pick-up minus that of another never-shown object's pick-up (wf.research.ob.exact)."""
    from wf.research.ob import exact as E
    a = C.ARMS[arm]
    vals = []
    for ep in eps:
        task = ep["rtask"] if a["task"] == "redrawn" else ep["task"]
        if not (ep["cls"] == "unseen" and 0 < ep["p"] < 1 and task[0] == "goal" and task[1] in ep["unseen"]):
            continue
        if ep["K"] < 2:
            continue
        p = ep["p"]
        others = [p] * (ep["K"] - 2) + [0.0] * (C.N_OBJ - ep["K"])
        al = E.arm_success(a, p, "aligned", p, others)
        sw = E.arm_success(a, p, "swapped", p, others)
        vals.append(E.logit(al) - E.logit(sw))
    return float(np.mean(vals)) if vals else float("nan")


def paired_diff(x: list[float], y: list[float]) -> dict:
    d = np.asarray(x, float) - np.asarray(y, float)
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    m = float(d.mean())
    return {"diff": m, "se": se, "z": (m / se if se > 0 else (0.0 if m == 0 else float("inf")))}


def compare(rows_a: list[dict], rows_b: list[dict], key: str, mask=None) -> dict:
    idx = [i for i in range(len(rows_a)) if (mask is None or mask(rows_a[i], rows_b[i]))]
    out = paired_diff([rows_a[i][key] for i in idx], [rows_b[i][key] for i in idx])
    out.update({"n": len(idx), "rate_ref": _rate([rows_b[i][key] for i in idx])})
    out["ok"] = bool(abs(out["diff"]) <= TOL_RATE or abs(out["z"]) <= Z_MAX)
    return out


def report_seed(path: str, arms=C.EXPANDED_ARMS) -> dict:
    eps = EP.read(path)
    rows = {a: per_episode(eps, a) for a in arms}
    texts = {a: D.arm_sequences(eps, a) for a in arms}
    hist = {a: [s.text[: s.text.rfind("> pick up the ")] for s in texts[a]] for a in arms}
    rep = {"file": path, "n": len(eps), "history_hash": history_hash(eps), "identical": {}, "law": {},
           "outcome": {}, "manipulation": {}}
    for a in arms:
        same = [hist[a][i].split("\n", 3)[3] == hist["P"][i].split("\n", 3)[3] for i in range(len(eps))]
        rep["identical"][a] = {"history_after_task_line_equal": bool(all(same)),
                               "task_line_equal_share": _rate([hist[a][i].split("\n")[2] == hist["P"][i].split("\n")[2]
                                                               for i in range(len(eps))])}
    def by_cls(c):
        return lambda r, s: r["cls"] == c
    for a in arms:
        if a == "P":
            continue
        law = {"neutral": compare(rows[a], rows["P"], "neutral"),
               "goal_unseen": compare(rows[a], rows["P"], "goal_unseen"),
               "goal_take": compare(rows[a], rows["P"], "goal_take"),
               "target_unseen": compare(rows[a], rows["P"], "target_unseen"),
               "target_front_shown": compare(rows[a], rows["P"], "target_front_shown")}
        for c in CLASSES:
            law[f"goal_take_{c}"] = compare(rows[a], rows["P"], "goal_take", by_cls(c))
        rep["law"][a] = law
        out = {"success": compare(rows[a], rows["P"], "success")}
        for c in CLASSES:
            out[f"success_{c}"] = compare(rows[a], rows["P"], "success", by_cls(c))
        rep["outcome"][a] = out
    for a in arms:
        rep["manipulation"][a] = {"observed": coupling_lor(rows[a]), "exact_expected": exact_coupling(eps, a)}
    rep["success_rate"] = {a: _rate([r["success"] for r in rows[a]]) for a in arms}
    rep["goal_take_rate"] = {a: _rate([r["goal_take"] for r in rows[a] if not r["neutral"]]) for a in arms}
    return rep


OUTCOME_CLAIMED_EQUAL = ("R",)     # outcome base rates are claimed equal to P's only for R


def verdict(rep: dict) -> dict:
    fails = []
    for a, v in rep["identical"].items():
        if not v["history_after_task_line_equal"]:
            fails.append(f"{a}: histories differ from P's")
        if C.ARMS[a]["task"] == "own" and v["task_line_equal_share"] != 1.0:
            fails.append(f"{a}: task lines differ from P's")
    for a, law in rep["law"].items():
        for k, v in law.items():
            if not v["ok"]:
                fails.append(f"{a}: {k} differs from P's (diff {v['diff']:+.4f}, z {v['z']:+.1f})")
    for a in OUTCOME_CLAIMED_EQUAL:
        if a in rep["outcome"]:
            for k, v in rep["outcome"][a].items():
                if v["diff"] != 0.0:
                    fails.append(f"{a}: outcome {k} differs from P's")
    m = rep["manipulation"]
    signs = {"P": 1, "A": -1, "S": 0, "R": 0}
    for a, s in signs.items():
        if a not in m:
            continue
        lo, se = m[a]["observed"]["lor"], m[a]["observed"]["se"]
        if s > 0 and not lo - 2 * se > 0:
            fails.append(f"{a}: coupling not positive ({lo:+.2f} +- {se:.2f})")
        if s < 0 and not lo + 2 * se < 0:
            fails.append(f"{a}: coupling not negative ({lo:+.2f} +- {se:.2f})")
        if s == 0 and abs(lo) > 3 * se:
            fails.append(f"{a}: coupling not zero ({lo:+.2f} +- {se:.2f})")
    return {"pass": not fails, "failures": fails}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(C.EXPANDED_ARMS))
    a = ap.parse_args(argv)
    arms = tuple(a.arms.split(","))
    reps = []
    for p in a.episodes:
        r = report_seed(p, arms)
        r["verdict"] = verdict(r)
        reps.append(r)
        print(p, json.dumps(r["verdict"]), file=sys.stderr)
    allpass = all(r["verdict"]["pass"] for r in reps)
    json.dump({"pass": allpass, "seeds": reps, "tol_rate": TOL_RATE, "z_max": Z_MAX}, open(a.out, "w"), indent=1)
    print(json.dumps({"pass": allpass, "n_files": len(reps)}))
    return 0 if allpass else 4


if __name__ == "__main__":
    raise SystemExit(main())
