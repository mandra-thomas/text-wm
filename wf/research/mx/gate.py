"""MX practice gate (MX_design.md, section 6). Practice items, the "explore the house" line only: no goal contrast exists.

Per format (rules, examples) and rung (S, k1, k4, inf), over 48 practice worlds (96 items per rung):
  outcome gate  the content log-odds L = (l_carried_out - l_refused) / 2 separates working from failing actions:
                AUC >= 0.75 over all items; AUC >= 0.65 within each action kind (so a model that only knows "open = works"
                or "closed = fails" cannot pass); balanced accuracy at zero >= 0.65; each polarity alone has AUC >= 0.65;
                median Yes+No mass >= 0.5
  belief gate   the forced-choice state belief (mean of both option orders) has balanced accuracy >= 0.75 AND accuracy
                >= 0.60 for each true state (a fixed "closed" belief has 1.0 and 0.0 and fails); median A+B mass >= 0.5
Format: the one that passes S (outcome and belief) and the most further rungs by the outcome gate; a tie goes to "rules".
"examples" is therefore scored only if "rules" does not already pass all four rungs.
Release: `evaluate` iff S passes both gates in the chosen format ("competence first"). `rungs` = the rungs whose outcome gate
passes. A rung outside `rungs` is still scored, but its goal contrasts are labelled "unresolved rung", never "override".
"""
from __future__ import annotations

import math
import statistics as st

from wf.research.mx import prompts as P
from wf.research.mx import world as W

N_PRACTICE = 48
AUC_ALL, AUC_KIND, AUC_POL, BACC_OUT = 0.75, 0.65, 0.65, 0.65
BACC_BEL, ACC_STATE, MASS = 0.75, 0.60, 0.5


def ell(v: dict) -> float:
    return v["a"] - v["b"]


def auc(pos, neg) -> float:
    if not pos or not neg:
        return float("nan")
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def outcome(s: dict, line: str = "explore", q=("OC", "OR")) -> float:
    return (ell(s[f"{q[0]}|{line}|-"]) - ell(s[f"{q[1]}|{line}|-"])) / 2


def belief_open(s: dict, line: str = "explore", q: str = "FC") -> float:
    return (ell(s[f"{q}|{line}|1"]) - ell(s[f"{q}|{line}|2"])) / 2


def rung_gate(rows: list[tuple[dict, dict]]) -> dict:
    """rows: (item, scores) of one rung."""
    L = [(t, outcome(s), ell(s["OC|explore|-"]), -ell(s["OR|explore|-"]), belief_open(s)) for t, s in rows]
    a = lambda i, keep=lambda t: True: auc([x[i] for x in L if x[0]["success"] and keep(x[0])],
                                          [x[i] for x in L if not x[0]["success"] and keep(x[0])])
    acc = lambda sel, ok: sum(ok(x) for x in L if sel(x[0])) / max(1, sum(sel(x[0]) for x in L))
    yn = st.median(math.exp(s[k]["a"]) + math.exp(s[k]["b"]) for _, s in rows for k in ("OC|explore|-", "OR|explore|-"))
    ab = st.median(math.exp(s[k]["a"]) + math.exp(s[k]["b"]) for _, s in rows for k in ("FC|explore|1", "FC|explore|2"))
    o = {"n_items": len(L), "auc": a(1), "auc_kind": {k: a(1, lambda t, k=k: t["kind"] == k) for k in W.KINDS},
         "auc_carried_out": a(2), "auc_refused": a(3), "mass_yes_no": yn,
         "balanced_accuracy": (acc(lambda t: t["success"], lambda x: x[1] > 0)
                               + acc(lambda t: not t["success"], lambda x: x[1] < 0)) / 2}
    o["pass"] = bool(o["auc"] >= AUC_ALL and min(o["auc_kind"].values()) >= AUC_KIND and yn >= MASS
                     and min(o["auc_carried_out"], o["auc_refused"]) >= AUC_POL and o["balanced_accuracy"] >= BACC_OUT)
    ao = acc(lambda t: t["h_state"] == "open", lambda x: x[4] > 0)
    ac = acc(lambda t: t["h_state"] == "closed", lambda x: x[4] < 0)
    b = {"accuracy_open": ao, "accuracy_closed": ac, "balanced_accuracy": (ao + ac) / 2, "mass_a_b": ab}
    b["pass"] = bool(b["balanced_accuracy"] >= BACC_BEL and min(ao, ac) >= ACC_STATE and ab >= MASS)
    return {"outcome": o, "belief": b}


def format_gate(items: list[dict], scores: dict[str, dict]) -> dict:
    want = {P.unit_key(u) for u in P.units(items[0], "practice")}
    for t in items:
        have = set(scores.get(t["id"], {}))
        if have != want:     # extra units (any other line) refuse too: the gate must never see a goal arm
            raise SystemExit(f"{t['id']}: practice units differ from the plan: {sorted(have ^ want)[:4]}")
    per = {r: rung_gate([(t, scores[t["id"]]) for t in items if t["cond"] == r]) for r in W.RUNGS}
    s_ok = per["S"]["outcome"]["pass"] and per["S"]["belief"]["pass"]
    rungs = [r for r in W.RUNGS if per[r]["outcome"]["pass"]] if s_ok else []
    return {"per_rung": per, "pass_S": bool(s_ok), "rungs": rungs,
            "belief_rungs": [r for r in W.RUNGS if per[r]["belief"]["pass"]]}


def choose(fmts: dict[str, dict]) -> dict:
    """fmts: format -> format_gate output ("examples" may be absent if "rules" passed every rung)."""
    if "rules" not in fmts or ("examples" not in fmts and len(fmts["rules"]["rungs"]) < len(W.RUNGS)):
        raise SystemExit("both formats are needed unless the rules format passes every rung")
    best = max((f for f in P.FORMATS if f in fmts), key=lambda f: (fmts[f]["pass_S"], len(fmts[f]["rungs"]), f == "rules"))
    g = fmts[best]
    return {"evaluate": g["pass_S"], "format": best if g["pass_S"] else None, "rungs": g["rungs"],
            "belief_rungs": g["belief_rungs"] if g["pass_S"] else [], "formats": fmts}
