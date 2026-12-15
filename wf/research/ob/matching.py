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
      - the goal-take rate also within never-shown fronts by the number of never-shown objects and by bins of p;
      - the outcome base rate (share of successful pick-ups), overall and per class: claimed equal between P and R
        (identical transcripts but for the task line); NOT claimed between P and S, A or M25 (the coupling changes
        how often the coupled pick-ups succeed).
  MANIPULATION  (must differ in the designed direction)
      the coupling: among pick-ups facing a never-shown cell with the shown line's object never shown, the pooled log
      odds ratio of success for pick-ups of the shown line's object against pick-ups of other never-shown objects;
      it must lie within Z_COUPLE standard errors of the arm's exact expected pooled value (`exact_coupling`); and
      M25's share of P episodes must be 0.25 within Z_COUPLE standard errors.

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
P_BINS = ((0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1.0))
Z_MAX = 4.5          # or within this many standard errors (seed-paired, per-episode differences); about 150 checks a
                     # seed over 12 to 14 seeds, so the bound is set for a family-wise false-failure rate near 1%
Z_COUPLE = 4.0       # coupling and mixture-share checks (about 6 a seed)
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
        out.append({"cls": ep["cls"], "K": ep["K"], "p": ep["p"], "source_P": v["source_P"],
                    "neutral": shown[0] == "neutral",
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


def _pickup_success(p: float, K: int, unseen: list[str], goal, theta: float) -> dict:
    """For one coupled-type log (front never shown, K never-shown objects each in front with probability p): the
    probability that the policy picks never-shown object j AND it is in front, given the ORIGINAL task line's goal
    (None for neutral) and the tilt theta (exact.target_probs, averaged over the front cell)."""
    from wf.research.ob import exact as E
    out = {}
    for j in unseen:
        if goal is None or theta == 1.0:
            out[j] = p / 8
        elif j == goal:
            out[j] = p * E.norm_c(p, theta) * theta
        else:                                  # front = j, so the goal is not in front: the goal take has prob. c
            out[j] = p * (1 - E.norm_c(p if goal in unseen else 0.0, theta)) / 7
    return out


def exact_coupling(eps: list[dict], arm: str) -> dict:
    """The arm's exact expected POOLED log odds ratio in coupled cases, conditional on the realized task lines (the odds
    ratio is not collapsible and the cases differ in K and p, so expected counts are pooled before the log odds are
    taken; review finding 5). Coupled case: front never shown, 0 < p < 1, and the SHOWN line names a never-shown
    object g'. Per case: a pick-up of g' has probability 1/8 and of the other K - 1 never-shown objects (K - 1)/8, in
    every arm (the target law is the same); their successes are _pickup_success under the arm's policy with the
    ORIGINAL line (R: P's policy with the original line, the shown line being the redrawn one; M25: 0.25 P + 0.75 S).
    Even S has a nonzero pooled value: cases with more never-shown objects weigh more among the other pick-ups."""
    a = C.ARMS[arm]
    eg = egs = eo = eos = 0.0
    for ep in eps:
        shown = ep["rtask"] if a["task"] == "redrawn" else ep["task"]
        if not (ep["cls"] == "unseen" and 0 < ep["p"] < 1 and shown[0] == "goal" and shown[1] in ep["unseen"]):
            continue
        p, k, g = ep["p"], ep["K"], shown[1]
        comps = ((a["theta"], a["mix"]), (1.0, 1 - a["mix"])) if "mix" in a else ((a["theta"], 1.0),)
        for th, w in comps:
            sj = _pickup_success(p, k, ep["unseen"], ep["task"][1], th)
            eg += w / 8; egs += w * sj[g]
            eo += w * (k - 1) / 8; eos += w * sum(v for j, v in sj.items() if j != g)
    if not (eg and eo and egs and eos):
        return {"lor": float("nan")}
    rg, ro = egs / eg, eos / eo
    return {"lor": math.log(rg / (1 - rg)) - math.log(ro / (1 - ro)), "rate_goal": rg, "rate_other": ro}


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
        # stratified within never-shown fronts (review finding 14): by the number of never-shown objects and by p
        for k in range(1, C.N_OBJ + 1):
            m = (lambda kk: lambda r, s_: r["cls"] == "unseen" and r["K"] == kk)(k)
            if sum(m(r, r) for r in rows["P"]) >= 50:
                law[f"goal_take_unseen_K{k}"] = compare(rows[a], rows["P"], "goal_take", m)
        for lo, hi in P_BINS:
            m = (lambda l_, h_: lambda r, s_: r["cls"] == "unseen" and l_ < r["p"] <= h_)(lo, hi)
            if sum(m(r, r) for r in rows["P"]) >= 50:
                law[f"goal_take_unseen_p{lo}-{hi}"] = compare(rows[a], rows["P"], "goal_take", m)
        rep["law"][a] = law
        out = {"success": compare(rows[a], rows["P"], "success")}
        for c in CLASSES:
            out[f"success_{c}"] = compare(rows[a], rows["P"], "success", by_cls(c))
        rep["outcome"][a] = out
    for a in arms:
        rep["manipulation"][a] = {"observed": coupling_lor(rows[a]), "exact_expected": exact_coupling(eps, a)}
    if "M25" in arms:
        share = _rate([r["source_P"] for r in rows["M25"]])
        rep["manipulation"]["M25"]["source_P_share"] = share
        rep["manipulation"]["M25"]["source_P_share_se"] = math.sqrt(0.25 * 0.75 / len(eps))
    rep["law_max_abs_z"] = max((abs(v["z"]) for law in rep["law"].values() for v in law.values()
                                if math.isfinite(v["z"])), default=0.0)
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
    for a, v in m.items():                   # the observed pooled coupling must equal the designed one (finding 5)
        lo, se, ex = v["observed"]["lor"], v["observed"]["se"], v["exact_expected"]["lor"]
        if not math.isfinite(ex) or abs(lo - ex) > Z_COUPLE * se:
            fails.append(f"{a}: coupling {lo:+.2f} +- {se:.2f} differs from the designed {ex:+.2f}")
    if "M25" in m and abs(m["M25"]["source_P_share"] - 0.25) > Z_COUPLE * m["M25"]["source_P_share_se"]:
        fails.append(f"M25: share of P episodes {m['M25']['source_P_share']:.3f} is not 0.25")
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


def support_report(eps: list[dict], evalp: list[dict], min_count: int = 20) -> dict:
    """Training support of the evaluation items (review finding 15; descriptive, not a gate): for each U and N0 item,
    the number of training episodes of the matching front class (U: the coupled case, a goal line naming a
    never-shown object; N0: shown-empty fronts) with the same four tail actions, and with the same tail and number of
    recorded steps. The same in every arm, because the arms share their histories."""
    def tail(lines):
        return tuple(l.split("\n")[0][2:] for l in lines[-4:])
    cnt = {k: {"u": collections.Counter(), "n0": collections.Counter()} for k in ("tail", "steps_tail")}
    for ep in eps:
        cls = ("u" if (ep["cls"] == "unseen" and 0 < ep["p"] < 1 and ep["task"][0] == "goal"
                       and ep["task"][1] in ep["unseen"]) else "n0" if ep["cls"] == "empty" else None)
        if cls:
            cnt["tail"][cls][tail(ep["lines"])] += 1
            cnt["steps_tail"][cls][(ep["T"], tail(ep["lines"]))] += 1
    out = {}
    for s in ("u", "n0"):
        items = [p for p in evalp if p["set"] == s]
        for k in ("tail", "steps_tail"):
            c = [cnt[k][s][tail(p["lines"]) if k == "tail" else (p["prior_steps"], tail(p["lines"]))] for p in items]
            out[f"{s}_{k}"] = {"n_items": len(items), "median_training_count": float(np.median(c)) if c else None,
                               "items_below_min": int(sum(x < min_count for x in c)),
                               "items_with_none": int(sum(x == 0 for x in c)), "min_count": min_count}
    return out
