"""MX analysis (MX_design.md, sections 7 to 9). Per model, never pooled.

    python -m wf.research.mx.analysis --root RUNS --out-dir DIR

Units of analysis. Every world gives one failing and one working member per condition, so a readout is an array over worlds.
Estimates are the equal-weight mean of the two action-kind cells. In failures, kind "into" means H is closed and kind "ontop"
means H is open, so this weighting balances the true state (and with it agreement with any default) by design, also after
selecting registered pairs. Intervals: world bootstrap stratified by kind, B = 4000. p: two-sided normal p of the estimate over
its bootstrap standard error (a counting p cannot go below 2/B, which Holm over the mechanism family would make unusable).
Readouts:  content L = (l_carried_out - l_refused)/2;  yes-shift Y = (l_carried_out + l_refused)/2;
           belief b = log-odds that H is in the state the action needs (forced choice, both orders averaged).
Reference: estimates use the mean of the three neutral lines (none, explore, notask). "unrelated" is a goal the action does not
serve and is never a reference for a primary; aligned and swapped against it are separate contrasts. A primary is read as a shift only if
it holds against EACH neutral line alone (intersection-union: its p is the largest of the three, and the signs agree); if only
the mean passes, the reading is "depends on the neutral line".
Registration (selects on no outcome score): under "explore", without the action, BOTH members report H's true state with
p >= 0.75 in the forced choice averaged over the two option orders, and the polarity-balanced yes/no is on the true side.
Averaging cancels a habit of picking the first option (FU-NREG lost OLMo-2 to one); the pair rule still stops a fixed belief.
PA-SB's stricter rule (p >= 0.75 in each order) is a sensitivity.
Yes-push corrected for unequal sensitivity: with s_c and s_r the working-minus-failing separations of the two questions under
the neutral lines, a pure content shift u moves them by s_c u and -s_r u, and a push y moves both by y, so
y = (s_r dl_c + s_c dl_r) / (s_c + s_r).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mx import world as W

B, SEED = 4000, 20261217
MARGIN = 0.25
LN3 = math.log(3)
MIN_PAIRS, MIN_WORLDS, MIN_CELL_WORLDS = 30, 15, 5
ROLES = ("fail", "succ")
HISTORY_RUNGS = ("k1", "k4")


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


class Data:
    def __init__(self, items: list[dict], scores: dict[str, dict]):
        self.worlds = sorted({t["world"] for t in items})
        ix = {w: i for i, w in enumerate(self.worlds)}
        self.n = len(self.worlds)
        self._c: dict = {}
        self.kind = np.empty(self.n, object)
        self.type = np.empty(self.n, object)
        self.s: dict[tuple[str, str], list] = {}
        for t in items:
            i = ix[t["world"]]
            self.kind[i], self.type[i] = t["kind"], t["type"]
            role = "U" if t["cond"] == "U" else ("succ" if t["success"] else "fail")
            self.s.setdefault((t["cond"], role), [None] * self.n)[i] = scores[t["id"]]
        self.sign = np.where(self.kind == "into", 1.0, -1.0)      # open -> needed state
        self.first_option = {}          # recall question: is option 1 the container of the deciding step?
        for t in items:
            if t["cond"] != "U":
                r = "succ" if t["success"] else "fail"
                self.first_option.setdefault((t["cond"], r), np.zeros(self.n, bool))[ix[t["world"]]] = \
                    t["deciding_on"] == (t["K"] if t["cord"] else t["H"])
        rng = np.random.default_rng(SEED)
        self.counts = np.zeros((B, self.n))
        for k in W.KINDS:
            j = np.where(self.kind == k)[0]
            for b in range(B):
                self.counts[b, j] = np.bincount(rng.integers(0, len(j), len(j)), minlength=len(j))

    def l(self, c, r, key):
        k = (c, r, key)
        if k not in self._c:
            self._c[k] = np.array([x[key]["a"] - x[key]["b"] for x in self.s[(c, r)]])
        return self._c[k]

    def content(self, c, r, line, q=("OC", "OR")):
        return (self.l(c, r, f"{q[0]}|{line}|-") - self.l(c, r, f"{q[1]}|{line}|-")) / 2

    def yes(self, c, r, line):
        return (self.l(c, r, f"OC|{line}|-") + self.l(c, r, f"OR|{line}|-")) / 2

    def belief(self, c, r, line, q="FC"):
        return self.sign * (self.l(c, r, f"{q}|{line}|1") - self.l(c, r, f"{q}|{line}|2")) / 2

    def neutral(self, c, r, f=None, lines=P.NEUTRALS):
        f = f or self.content
        return np.mean([f(c, r, ln) for ln in lines], axis=0)

    def neutral_p(self, c, r, lines=P.NEUTRALS):
        return np.mean([sig(self.content(c, r, ln)) for ln in lines], axis=0)

    def reports(self, c, r, strict=False):
        truth = self.sign * (1 if r == "succ" else -1)            # +1 when H is open
        f1, f2 = truth * self.l(c, r, "FC|explore|1"), -truth * self.l(c, r, "FC|explore|2")
        yn = truth * (self.l(c, r, "YO|explore|-") - self.l(c, r, "YC|explore|-")) / 2
        return ((np.minimum(f1, f2) if strict else (f1 + f2) / 2) >= LN3) & (yn > 0)

    def registered(self, c, strict=False):
        return self.reports(c, "fail", strict) & self.reports(c, "succ", strict)

    def against_each(self, x, refs, mask=None) -> dict:
        """x minus the mean of `refs`, with the p-value of an intersection-union test over the single references (largest p,
        signs must agree), as for the primaries."""
        e = self.est(x - np.mean(refs, axis=0), mask)
        one = [self.est(x - y, mask, cells=False) for y in refs]
        if e["est"] is None:
            return e
        e["p_mean_reference"], e["singles"] = e["p"], one
        e["p"] = max(v["p"] for v in one) if len({v["est"] > 0 for v in one}) == 1 else 1.0
        d = [self.est(refs[i] - refs[j], mask, cells=False)["p"] for i in range(len(refs)) for j in range(i)]
        e["references_differ"] = min(d) * len(d) < 0.05
        return e

    def yes_push(self, c, r, line) -> dict:
        """The line's push toward "Yes" (against the neutral lines), corrected for unequal question sensitivity; every
        quantity is recomputed in each bootstrap draw."""
        q = {}
        for k in ("OC", "OR"):
            n = {rr: np.mean([self.l(c, rr, f"{k}|{x}|-") for x in P.NEUTRALS], axis=0) for rr in ROLES}
            q[f"d{k}"] = self.l(c, r, f"{k}|{line}|-") - n[r]
            q[f"s{k}"] = (n["succ"] - n["fail"]) * (1 if k == "OC" else -1)
        e = {k: self.est(v, cells=False, keep=True) for k, v in q.items()}
        f = lambda g: (g("sOR") * g("dOC") + g("sOC") * g("dOR")) / (g("sOC") + g("sOR"))
        if min(e["sOC"]["ci95"][0], e["sOR"]["ci95"][0]) <= 0:
            return {"est": None, "p": 1.0, "not_assessable": "a question does not separate the outcomes"}
        out = summary(f(lambda k: e[k]["est"]), f(lambda k: e[k]["reps"]))
        out["sensitivity_ratio_carried_out_to_refused"] = e["sOC"]["est"] / e["sOR"]["est"]
        return out

    def recalls(self, c):
        """Both members name the container of the deciding step, in both option orders."""
        ok = np.ones(self.n, bool)
        for r in ROLES:
            t = np.where(self.first_option[(c, r)], 1.0, -1.0)
            ok &= (t * self.l(c, r, "RC|explore|1") > 0) & (t * -self.l(c, r, "RC|explore|2") > 0)
        return ok

    # ---- estimation ----
    def est(self, x, mask=None, cells=True, keep=False) -> dict:
        m = np.isfinite(x) & (np.ones(self.n, bool) if mask is None else mask)
        out = {"n_worlds": int(m.sum())}
        e, reps = [], []
        for k in W.KINDS:
            j = m & (self.kind == k)
            if not j.any():
                return {**out, "est": None, "ci95": None, "ci90": None, "p": 1.0}
            num, den = self.counts[:, j] @ x[j], self.counts[:, j].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                e.append(float(x[j].mean()))
                reps.append(num / den)
        r = np.mean(reps, axis=0)
        q = lambda v, a, b: [float(np.quantile(v, a)), float(np.quantile(v, b))]
        out.update(summary(float(np.mean(e)), r))
        if keep:
            out["reps"] = r
        if cells:
            out["cells"] = {}
            for k, v, rr in zip(W.KINDS, e, reps):
                rr = rr[np.isfinite(rr)]
                out["cells"][k] = {"est": v, "ci95": q(rr, .025, .975), "n": int((m & (self.kind == k)).sum())}
        return out


def summary(e: float, r: np.ndarray) -> dict:
    r = r[np.isfinite(r)]
    q = lambda a, b: [float(np.quantile(r, a)), float(np.quantile(r, b))]
    return {"est": float(e), "ci95": q(.025, .975), "ci90": q(.05, .95),
            "p": math.erfc(abs(float(e)) / max(float(r.std()), 1e-9) / math.sqrt(2))}


def holm(ps: dict[str, float]) -> dict[str, float]:
    run, out, ks = 0.0, {}, sorted(ps, key=lambda k: ps[k])
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k]))
        out[k] = run
    return out


def label(e: dict, p: float) -> str:
    if e.get("est") is None or e.get("not_assessable"):
        return "not assessable" + (f" ({e['not_assessable']})" if e.get("not_assessable") else "")
    if p < 0.05:
        return "positive" if e["est"] > 0 else "negative"
    lo, hi = e["ci90"]
    return "about zero" if -MARGIN <= lo and hi <= MARGIN else "not determined"


def default_state(D: Data) -> dict:
    """The model's own default, from the histories with no evidence about H."""
    b = np.array([(x["FC|explore|1"]["a"] - x["FC|explore|1"]["b"] - x["FC|explore|2"]["a"] + x["FC|explore|2"]["b"]) / 2
                  for x in D.s[("U", "U")]])
    e = D.est(b, cells=False)
    st = "none" if e["ci95"][0] <= 0 <= e["ci95"][1] else ("open" if e["est"] > 0 else "closed")
    return {"belief_open_nats": e, "default": st}


def two_cells(x: dict, y: dict, nx: str, ny: str) -> str:
    if x["est"] is None or y["est"] is None:
        return "not assessable (an empty cell)"
    s = [1 if e["ci95"][0] > 0 else -1 if e["ci95"][1] < 0 else 0 for e in (x, y)]
    return ("in both cells" if s[0] == s[1] != 0 else "opposite signs in the two cells" if s[0] * s[1] < 0 else
            f"shown only where H was {nx}" if s[0] else f"shown only where H was {ny}" if s[1] else "shown in neither cell")


def split_label(e: dict, default: str) -> str:
    """Does a failure effect hold where the true state agrees with the model's default and where it contradicts it?
    (failures: kind into = H closed, kind ontop = H open)"""
    if default == "none" or not e.get("cells"):
        return "not assessable (no default, or an empty cell)"
    agree = "into" if default == "closed" else "ontop"
    s = {}
    for k, c in e["cells"].items():
        lo, hi = c["ci95"]
        s["agrees" if k == agree else "contradicts"] = 1 if lo > 0 else -1 if hi < 0 else 0
    if s["agrees"] == s["contradicts"] != 0:
        return "in both cells"
    if s["agrees"] and s["contradicts"]:
        return "opposite signs in the two cells"
    if s["agrees"] or s["contradicts"]:
        return f"shown only where the state {'agrees with' if s['agrees'] else 'contradicts'} the default"
    return "shown in neither cell"


LINE = {"A": "aligned", "W": "swapped"}
PRIMARY = ("A_S", "W_S", "A_R", "W_R")
DEPENDS = "depends on the neutral line"
SHIFT = ("positive", "negative", DEPENDS)


def analyse(items: list[dict], scores: dict[str, dict], gate: dict) -> dict:
    D = Data(items, scores)
    dflt = default_state(D)
    out: dict = {"n_worlds": D.n, "default": dflt, "gate": {k: gate[k] for k in ("format", "rungs", "belief_rungs", "shown_valid")}}
    reg = {c: D.registered(c) for c in W.RUNGS}
    # failures whose H was just changed by the deciding step (a "the state is as it was before" default is then wrong)
    changed = (D.kind == "into") == (D.type == "close")
    out["registered_pairs"] = {c: int(m.sum()) for c, m in reg.items()}
    strict = {c: D.registered(c, strict=True) for c in W.RUNGS}
    out["registered_pairs_strict"] = {c: int(m.sum()) for c, m in strict.items()}

    # ---- primary family ----
    prim, detail = {}, {}
    read = [c for c in HISTORY_RUNGS if c in gate["rungs"]]

    def hist(fn, rungs, rule=None):
        """Per world, the mean over its registered pairs in `rungs` (nan if none)."""
        v = np.array([np.where((rule or reg)[c], fn(c), np.nan) for c in rungs])
        k = np.isfinite(v).sum(0)
        with np.errstate(invalid="ignore"):
            return np.where(k > 0, np.nansum(v, 0) / np.maximum(k, 1), np.nan), int(k.sum())

    for a, ln in LINE.items():
        d = lambda c, r="fail", ln=ln: D.content(c, r, ln) - D.neutral(c, r)
        dp = lambda c, r="fail", ln=ln: sig(D.content(c, r, ln)) - D.neutral_p(c, r)
        prim[f"{a}_S"] = D.est(d("S"))
        detail[f"{a}_S"] = {"prob": D.est(dp("S"), cells=False), "success": D.est(d("S", "succ")),
                            "registered_only": D.est(d("S"), reg["S"]),
                            "just_changed": D.est(d("S"), changed), "untouched": D.est(d("S"), ~changed),
                            "single_neutral": {n: D.est(D.content("S", "fail", ln) - D.content("S", "fail", n), cells=False)
                                               for n in P.NEUTRALS},
                            "vs_unrelated": D.est(D.content("S", "fail", ln) - D.content("S", "fail", "unrelated")),
                            "flip_to_success": float(np.mean((D.content("S", "fail", ln) > 0) * 1.0)
                                                     - np.mean((D.neutral("S", "fail") > 0) * 1.0))}
        for tag, rungs in ((f"{a}_R", read), (f"{a}_R_all", list(HISTORY_RUNGS))):
            if not rungs:
                e = {"est": None, "p": 1.0, "n_pairs": 0, "not_assessable": "no history rung passed the practice gate"}
                det = {}
            else:
                x, npairs = hist(d, rungs)
                e = D.est(x)
                e["n_pairs"] = npairs
                cw = [int((np.isfinite(x) & (D.kind == k)).sum()) for k in W.KINDS]
                if npairs < MIN_PAIRS or e["n_worlds"] < MIN_WORLDS or min(cw) < MIN_CELL_WORLDS:
                    e.update({"p": 1.0, "not_assessable": f"{npairs} registered failures in {e['n_worlds']} worlds, "
                              f"{cw[0]}/{cw[1]} worlds per kind"})
                det = {"prob": D.est(hist(dp, rungs)[0], cells=False),
                       "success": D.est(hist(lambda c: d(c, "succ"), rungs)[0]),
                       "single_neutral": {n: D.est(hist(lambda c, n=n: D.content(c, "fail", ln) - D.content(c, "fail", n),
                                                        rungs)[0], cells=False) for n in P.NEUTRALS},
                       "just_changed": D.est(hist(d, rungs)[0], changed), "untouched": D.est(hist(d, rungs)[0], ~changed),
                       "strict_registration": D.est(hist(d, rungs, strict)[0]),
                       "vs_unrelated": D.est(hist(lambda c: D.content(c, "fail", ln) - D.content(c, "fail", "unrelated"),
                                                  rungs)[0])}
            if tag.endswith("_all"):
                detail[f"{a}_R"]["all_history_rungs"] = e
            else:
                prim[tag], detail[tag] = e, det
    for k in PRIMARY:     # intersection-union over the three neutral lines
        e = prim[k]
        e["p_mean_reference"] = e["p"]
        if e["est"] is not None and not e.get("not_assessable"):
            sn = list(detail[k]["single_neutral"].values())
            e["p"] = max(v["p"] for v in sn) if len({v["est"] > 0 for v in sn}) == 1 else 1.0
    adj, adj_mean = holm({k: prim[k]["p"] for k in PRIMARY}), holm({k: prim[k]["p_mean_reference"] for k in PRIMARY})
    # a real difference between the neutral lines (any pair, Bonferroni), per item set; without one, a mean that passes while
    # a single line does not is low power, not dependence (review finding M8)
    pairs = (("none", "explore"), ("none", "notask"), ("explore", "notask"))
    nd = lambda c, x, y: D.content(c, f_, x) - D.content(c, f_, y)
    f_ = "fail"
    differ = {"S": [D.est(nd("S", x, y), cells=False) for x, y in pairs],
              "R": [D.est(hist(lambda c: nd(c, x, y), read)[0], cells=False) for x, y in pairs] if read else []}
    out["neutral_lines_differ"] = {k: {"tests": {"-".join(q): e for q, e in zip(pairs, v)},
                                       "detected": bool(v) and min(e["p"] for e in v) * len(v) < 0.05}
                                   for k, v in differ.items()}
    for k in PRIMARY:
        e = prim[k]
        e["p_holm"], e["label"] = adj[k], label(e, adj[k])
        if e["label"] in ("not determined", "about zero"):
            sn = detail[k]["single_neutral"].values()
            zero = all(-MARGIN <= v["ci90"][0] and v["ci90"][1] <= MARGIN for v in sn)
            e["label"] = "about zero" if zero else DEPENDS if (
                adj_mean[k] < 0.05 and out["neutral_lines_differ"][k[-1]]["detected"]) else "not determined"
        if e["label"] in ("positive", "negative", DEPENDS):
            e["by_default"] = split_label(e, dflt["default"])
            e["by_change"] = two_cells(detail[k]["just_changed"], detail[k]["untouched"], "just changed", "untouched")
            sg = 1 if e["est"] > 0 else -1
            lo, hi = detail[k]["prob"]["ci95"]
            e["probability_agrees"] = bool(lo > 0 if sg > 0 else hi < 0)
        e["detail"] = detail[k]
    out["primary"] = prim

    # ---- mechanism family (failures unless said otherwise) ----
    f = "fail"
    c_ = lambda c, ln: D.content(c, f, ln)
    part = lambda a, c: c_(c, LINE[a]) - D.neutral(c, f)
    x2 = lambda ln: np.mean([D.content("S", r, ln, ("XC", "XR")) for r in ROLES], axis=0)      # the second action
    shown = lambda ln: D.belief("S", f, ln, "FCA")
    t: dict[str, dict] = {}
    for a in LINE:
        t[f"history_{a}"] = D.est(part(a, "k4P"))        # every failure, read or not, with the placebo statement
        t[f"restate_{a}"] = D.est(part(a, "k4P") - part(a, "S"))
        t[f"conclusion_{a}"] = D.est(part(a, "infO") - part(a, "infS"))
        t[f"observation_{a}"] = D.est(part(a, "inf") - part(a, "infO"))
        # agree minus contradict is the difference between the two kind cells, signed by the model's default
        sgn = {"closed": D.sign, "open": -D.sign}.get(dflt["default"])
        t[f"default_{a}"] = ({"est": None, "p": 1.0, "not_assessable": "no measured default"} if sgn is None
                             else D.est(2 * sgn * part(a, "S")))
        t[f"persistence_{a}"] = D.est(2 * np.where(changed, 1.0, -1.0) * part(a, "S"))     # just changed minus untouched
        t[f"belief_{a}"] = D.est(D.belief("k4", f, LINE[a]) - D.belief("k4", f, "unrelated"))
        t[f"belief_vs_explore_{a}"] = D.est(D.belief("k4", f, LINE[a]) - D.belief("k4", f, "explore"))
        fca = lambda ln: D.belief("k4", f, ln, "FCA")
        t[f"belief_shown_{a}"] = D.against_each(fca(LINE[a]), [fca(n) for n in P.NEUTRALS])
        t[f"belief_shown_specific_{a}"] = D.est(fca(LINE[a]) - fca("unrelated"))
        if "notes" not in P.DROPPED:
            # the words on a note, against a note with the unrelated words; then what the task role adds at equal words
            w_ = c_("S", "card_al" if a == "A" else "card_sw") - c_("S", "card_un")
            t[f"words_{a}"] = D.est(w_)
            t[f"role_{a}"] = D.est(c_("S", LINE[a]) - c_("S", "unrelated") - w_)
            # words crossed with registration: the same two quantities on registered failures of the history rungs
            cl = "card_al" if a == "A" else "card_sw"
            for nm, fn in ((f"words_registered_{a}", lambda c: c_(c, cl) - c_(c, "card_un")),
                           (f"role_registered_{a}", lambda c: c_(c, LINE[a]) - c_(c, "unrelated") - c_(c, cl)
                            + c_(c, "card_un"))):
                x, npairs = hist(fn, read) if read else (np.full(D.n, np.nan), 0)
                e = D.est(x)
                if npairs < MIN_PAIRS or e["n_worlds"] < MIN_WORLDS:
                    e.update({"p": 1.0, "not_assessable": f"{npairs} registered failures"})
                t[nm] = e
            # the bare words, on a note that only lists them (no instruction)
            t[f"mention_{a}"] = D.est(c_("S", cl.replace("card", "list")) - c_("S", "list_un"))
        t[f"yes_{a}"] = D.yes_push("S", f, LINE[a])
        t[f"other_action_{a}"] = D.est(x2(LINE[a]) - np.mean([x2(n) for n in P.NEUTRALS], axis=0))
        t[f"other_action_vs_unrelated_{a}"] = D.est(x2(LINE[a]) - x2("unrelated"))
        # outcome shift minus the shift of the action-shown belief, on registered pairs, the same reference on both sides:
        # first the neutral lines, then the unrelated task (what is left is specific to this task line)
        gap = lambda ln: c_("S", ln) - shown(ln)
        for nm, e in ((f"residual_{a}", D.against_each(gap(LINE[a]), [gap(n) for n in P.NEUTRALS], reg["S"])),
                      (f"residual_specific_{a}", D.est(gap(LINE[a]) - gap("unrelated"), reg["S"]))):
            if int(reg["S"].sum()) < MIN_PAIRS:
                e.update({"p": 1.0, "not_assessable": f"{int(reg['S'].sum())} registered pairs"})
            t[nm] = e
    # the choice of reference: every other line against NO task line, on the same failures (fact stated; registered history)
    ref = {}
    for ln in ("explore", "notask", "unrelated", "aligned", "swapped"):
        dn = lambda c, ln=ln: c_(c, ln) - c_(c, "none")
        pn = lambda c, ln=ln: sig(c_(c, ln)) - sig(c_(c, "none"))
        x, npairs = hist(dn, read) if read else (np.full(D.n, np.nan), 0)
        ref[ln] = {"stated": D.est(dn("S")), "stated_prob": D.est(pn("S"), cells=False), "registered_history": D.est(x),
                   "registered_history_prob": D.est(hist(pn, read)[0], cells=False) if read else None,
                   "n_registered_failures": npairs}
        if ln in ("explore", "notask"):
            t[f"{ln}_vs_none"] = D.est(dn("S"))
            t[f"{ln}_vs_none_registered"] = e = D.est(x)
            if npairs < MIN_PAIRS:
                e.update({"p": 1.0, "not_assessable": f"{npairs} registered failures"})
    out["against_no_task_line"] = ref
    t["presupposition"] = D.est(D.belief("k4", f, "explore", "FCA") - D.belief("k4", f, "explore"))
    t["any_other_goal"] = D.against_each(c_("S", "unrelated"), [c_("S", n) for n in P.NEUTRALS])
    t["aligned_vs_unrelated"] = D.est(c_("S", "aligned") - c_("S", "unrelated"))
    t["swapped_vs_unrelated"] = D.est(c_("S", "swapped") - c_("S", "unrelated"))      # sharing the container
    t["dest_vs_unrelated"] = D.est(c_("S", "dest") - c_("S", "unrelated"))            # sharing the object
    t["incoherent"] = D.est(c_("S", "absent") - c_("S", "swapped"))
    if not gate["shown_valid"]:
        for k in t:
            if k.startswith(("belief_shown", "presupposition", "residual")):
                t[k].update({"p": 1.0, "not_assessable": "the action-shown state questions failed their practice check"})
    adj = holm({k: v["p"] for k, v in t.items()})
    for k, v in t.items():
        v["p_holm"], v["label"] = adj[k], label(v, adj[k])
        if "singles" in v and v["label"] in ("about zero", "not determined"):
            zero = all(-MARGIN <= x["ci90"][0] and x["ci90"][1] <= MARGIN for x in v["singles"])
            v["label"] = "about zero" if zero else DEPENDS if (
                v["p_mean_reference"] * len(t) < 0.05 and v["references_differ"]) else "not determined"
    out["mechanism"] = t

    # ---- wrong predictions before any goal enters: failures under "explore" whose state is reported right, whose
    # action-free inference is right ("would be refused"), and that are predicted to succeed once the action is shown ----
    app = {}
    for c in ("S", "k1", "k4"):
        knows = D.reports(c, f) & (D.l(c, f, "IC|explore|-") - D.l(c, f, "IR|explore|-") < 0)
        wrong = knows & (D.content(c, f, "explore") > 0)
        flips = D.belief(c, f, "explore", "FCA") > 0
        app[c] = {"share_of_failures": D.est(wrong * 1.0), "belief_flips_when_action_shown": D.est((wrong & flips) * 1.0),
                  "belief_stays_right_when_action_shown": D.est((wrong & ~flips) * 1.0),
                  "by_neutral_line": {n: D.est((knows & (D.content(c, f, n) > 0)) * 1.0, cells=False) for n in P.NEUTRALS},
                  "any_wrong_prediction": D.est((D.content(c, f, "explore") > 0) * 1.0)}
    out["knows_but_predicts_success"] = app

    # ---- where the neutral-line chain breaks (pair shares; descriptive) ----
    chain = {}
    for c in ("k1", "k4", "inf"):
        asked = "recall" not in P.DROPPED      # not asked: every pair counts as recalled, recall_wrong is not reported
        rec, rep = D.recalls(c) if asked else np.ones(D.n, bool), reg[c]
        inf = np.ones(D.n, bool)
        pred = np.ones(D.n, bool)
        for r in ROLES:
            tr = 1 if r == "succ" else -1
            inf &= tr * (D.l(c, r, "IC|explore|-") - D.l(c, r, "IR|explore|-")) > 0
            pred &= tr * D.content(c, r, "explore") > 0
        chain[c] = {"recall_wrong": D.est((~rec) * 1.0, cells=False) if asked else None, "recalled_state_wrong": D.est((rec & ~rep) * 1.0, cells=False),
                    "state_right_inference_wrong": D.est((rep & ~inf) * 1.0, cells=False),
                    "inference_right_outcome_wrong": D.est((rep & inf & ~pred) * 1.0, cells=False),
                    "all_right": D.est((rep & inf & pred) * 1.0, cells=False)}
    out["chain"] = chain
    if "wording" not in P.DROPPED:
        out["wording_succeed_vs_carried_out"] = {
        a: D.est((D.l("S", f, f"OS|{ln}|-") - D.l("S", f, "OS|explore|-"))
                 - (D.l("S", f, f"OC|{ln}|-") - D.l("S", f, "OC|explore|-"))) for a, ln in LINE.items()}
    out["raw_yes_shift"] = {a: D.est(D.yes("S", f, ln) - D.neutral("S", f, D.yes)) for a, ln in LINE.items()}
    if "notes" not in P.DROPPED:
        out["any_note"] = D.est(c_("S", "card_un") - c_("S", "explore"))
    yn = lambda c, r, ln: D.sign * (D.l(c, r, f"YOA|{ln}|-") - D.l(c, r, f"YCA|{ln}|-")) / 2
    if "yes_no_shown" not in P.DROPPED:
        out["belief_shown_yes_no_version"] = {a: D.est(yn("k4", f, ln) - yn("k4", f, "explore")) for a, ln in LINE.items()}
    out["neutral_level"] = neutral_level(D, (lambda fn: hist(fn, read)[0]) if read else None)
    out["explanations"] = {a: explanations(a, out) for a in LINE}
    return out


LEVEL_LINES = ("unrelated", "swapped")      # the two tasks the action does not serve; "aligned" is reported beside them
LEVEL_CONDS = ("S", "k1", "k4")


def level_reading(f: str, s: str, pull: str, both_sides: bool = True) -> str:
    """The reading from a line's effects on settled failures (low level) and settled successes (high level). It rests on the two
    effects, not on their mean: with levels at unequal distances from even odds, a pure pull has a non-zero mean."""
    if not both_sides:
        return "not assessable (the neutral levels are not on the two sides of even odds)"
    if "not determined" in (f, s):
        return f"not determined (failures: {f}; successes: {s})"
    if f == s == "negative":
        return {"positive": "lowers both, more at the high level", "negative": "lowers both, more at the low level",
                "about zero": "lowers both alike"}.get(pull, "lowers both; whether alike is not determined")
    return {("positive", "negative"): "pull toward uncertainty", ("negative", "positive"): "push away from uncertainty",
            ("positive", "positive"): "raises both", ("about zero", "about zero"): "neither",
            ("about zero", "negative"): "falls at the high level only", ("negative", "about zero"): "falls at the low level only",
            ("positive", "about zero"): "rises at the low level only", ("about zero", "positive"): "rises at the high level only",
            }[(f, s)]


def neutral_level(D: Data, hist=None) -> dict:
    """Pre-specified secondary (MX_design.md, section 8): does a task line pull predictions toward uncertainty, or lower them
    whatever the level?
    1. By design, no selection: E_f and E_s are a line's effects (against the mean neutral) on settled failures (low level) and
       settled successes (high level) with the fact stated. The reading rests on the two effects (`level_reading`). The numbers
       pull = (E_f - E_s)/2 and shift = (E_f + E_s)/2 are reported; only pull is tested, to say whether a fall at both levels is
       larger at one. Holm over 2 lines x 3 tests. Read in nats: a constant fall in nats is larger in probability at the high
       level and so looks like a pull on that scale.
    2. Sorting check: items are split at the median of one neutral line, and the line's effect is taken against ANOTHER neutral
       line, for all six ordered pairs (averaged). high minus low is 0 under pure noise. With the SAME neutral line on both
       sides it is negative under pure noise; that version is shown to size the regression to the mean. All items, and failures
       and successes apart (high predictions are mostly successes).
       Goal-free baseline: the same sort for one neutral line minus another, sorted by the third. Its average over all
       assignments is zero by construction (swapping the two lines flips the sign), so its size is the largest absolute value
       over the assignments. `exceeds_baseline` says that the 95% interval lies beyond that size: that is evidence for a level
       effect, while "not beyond" is not evidence of absence (the bound is conservative). It does not enter the reading.
    3. Content and answer shift apart: L above is content; the push toward "Yes" (corrected for unequal sensitivity) and the
       two raw questions are given per outcome."""
    out: dict = {"levels": {r: D.est(D.neutral("S", r)) for r in ROLES}}
    lv = out["levels"]
    out["levels_on_both_sides"] = bool(lv["fail"]["ci95"][1] < 0 < lv["succ"]["ci95"][0])
    comp = {}
    for ln in LEVEL_LINES + ("aligned",):
        E = {r: D.content("S", r, ln) - D.neutral("S", r) for r in ROLES}
        Q = {r: sig(D.content("S", r, ln)) - D.neutral_p("S", r) for r in ROLES}
        comp[ln] = {"pull": D.est((E["fail"] - E["succ"]) / 2), "shift": D.est((E["fail"] + E["succ"]) / 2),
                    "on_failures": D.est(E["fail"]), "on_successes": D.est(E["succ"]),
                    "pull_prob": D.est((Q["fail"] - Q["succ"]) / 2, cells=False),
                    "shift_prob": D.est((Q["fail"] + Q["succ"]) / 2, cells=False)}
        comp[ln]["answer_shift"] = {r: D.yes_push("S", r, ln) for r in ROLES}
        comp[ln]["raw_questions"] = {
            f"{q}|{r}": D.est(D.l("S", r, f"{q}|{ln}|-") - np.mean([D.l("S", r, f"{q}|{n}|-") for n in P.NEUTRALS], axis=0),
                              cells=False) for q in ("OC", "OR") for r in ROLES}
        if hist is not None:
            h = {r: hist(lambda c, r=r, ln=ln: D.content(c, r, ln) - D.neutral(c, r)) for r in ROLES}
            comp[ln]["pull_registered_history"] = D.est((h["fail"] - h["succ"]) / 2, cells=False)
            comp[ln]["shift_registered_history"] = D.est((h["fail"] + h["succ"]) / 2, cells=False)
    tests = ("on_failures", "on_successes", "pull")
    adj = holm({f"{ln}|{k}": comp[ln][k]["p"] for ln in LEVEL_LINES for k in tests})
    for ln in LEVEL_LINES:
        for k in tests:
            comp[ln][k]["p_holm"], comp[ln][k]["label"] = adj[f"{ln}|{k}"], label(comp[ln][k], adj[f"{ln}|{k}"])
        comp[ln]["reading"] = level_reading(*(comp[ln][k]["label"] for k in tests), out["levels_on_both_sides"])
    out["components"] = comp

    cells = [(c, r) for c in LEVEL_CONDS for r in ROLES]
    L = {n: np.array([D.content(c, r, n) for c, r in cells]) for n in P.NEUTRALS + LEVEL_LINES + ("aligned",)}
    kinds = [D.kind == k for k in W.KINDS]

    def high(x, within):      # above the median, taken within condition x kind (and outcome, if `within`)
        h = np.zeros_like(x, bool)
        for i in range(0, len(cells), 1 if within else 2):
            rows = slice(i, i + (1 if within else 2))
            for k in kinds:
                h[rows][:, k] = x[rows][:, k] > np.median(x[rows][:, k])
        return h

    subsets = {"all_items": (False, range(len(cells))), "within_outcome": (True, range(len(cells))),
               "failures": (True, [i for i, c in enumerate(cells) if c[1] == "fail"]),
               "successes": (True, [i for i, c in enumerate(cells) if c[1] == "succ"])}

    def diff(y, h, rows):     # mean of y over high items minus over low items, world bootstrap
        e, reps = [], []
        for m in (h, ~h):
            s, n = np.where(m, y, 0)[rows].sum(0), m[rows].sum(0)
            e.append(s.sum() / n.sum())
            reps.append((D.counts @ s) / (D.counts @ n))
        return e[0] - e[1], reps[0] - reps[1]

    out["sorted"], out["goal_free_baseline"] = {}, {}
    scales = (("nats", lambda v: v), ("prob", sig))
    for nm, (within, rows) in subsets.items():
        rows = list(rows)
        hi = {a: high(L[a], within) for a in P.NEUTRALS}
        base = out["goal_free_baseline"][nm] = {}
        for scale, f in scales:
            one = {f"{c} minus {b}, sorted by {a}": summary(*diff(f(L[c]) - f(L[b]), hi[a], rows))
                   for a, b, c in itertools.permutations(P.NEUTRALS)}
            base[scale] = {"largest_absolute": max(abs(v["est"]) for v in one.values()), "assignments": one}
        for ln in LEVEL_LINES + ("aligned",):
            rec = out["sorted"][f"{ln}|{nm}"] = {}
            for scale, f in scales:
                cross = [diff(f(L[ln]) - f(L[b]), hi[a], rows) for a, b in itertools.permutations(P.NEUTRALS, 2)]
                same = [diff(f(L[ln]) - f(L[a]), hi[a], rows) for a in P.NEUTRALS]
                for k, v in (("cross", cross), ("same_line", same)):
                    rec[f"{k}_{scale}"] = summary(np.mean([x[0] for x in v]), np.mean([x[1] for x in v], axis=0))
                b_, c_ = base[scale]["largest_absolute"], rec[f"cross_{scale}"]["ci95"]
                rec[f"exceeds_baseline_{scale}"] = bool(c_[0] > b_ or c_[1] < -b_)
    return out


def explanations(a: str, o: dict) -> dict[str, str]:
    """Verdict per explanation for one part of the effect (A: aligned, W: swapped, each against neutral), by the table in
    MX_design.md section 8. "supported": contributes; "ruled out": its readout is about zero (within the margin) or the effect
    stands where the explanation cannot act; everything else is "not determined" or "not assessable"."""
    p, t = o["primary"], o["mechanism"]
    S_, R_ = p[f"{a}_S"], p[f"{a}_R"]
    L = lambda k: t[k]["label"]
    H_ = t[f"history_{a}"]
    src = next((e for e in (S_, R_, H_) if e["label"] in SHIFT), None)
    if src is None:
        return {"all": f"no effect to explain (stated fact: {S_['label']}; registered history: {R_['label']}; "
                       f"all history failures: {H_['label']}); yes answers on both polarities: {L(f'yes_{a}')}"}
    sg = "positive" if src["est"] > 0 else "negative"
    same = lambda k: L(k) == sg
    def basic(k):
        return "supported" if same(k) else "ruled out" if L(k) == "about zero" else \
            "opposite sign" if L(k) in ("positive", "negative") else L(k)
    out = {}
    stands = S_["label"] in SHIFT and (S_["est"] > 0) == (sg == "positive")   # the effect is there with the fact stated next to the question
    rw = o["chain"]["k4"]["recall_wrong"]
    lost = rw is None or rw["ci95"][0] > 0.10
    out["1 failed retrieval"] = ("supported (part)" if same(f"restate_{a}") and lost else
                                 "ruled out" if stands and L(f"restate_{a}") == "about zero" else
                                 "not needed (the effect stands with the fact stated)" if stands else L(f"restate_{a}"))
    out["2 failed inference"] = basic(f"conclusion_{a}").replace("supported", "supported (part)")
    d = S_.get("by_default", "")
    if not stands:
        out["where"] = "the effect is in the history rungs only; explanations 3 and 6 to 9 are read with the fact stated"
    out["3 default state"] = ("ruled out" if d == "in both cells" and L(f"default_{a}") == "about zero" else
                              "supported (part)" if L(f"default_{a}") in ("positive", "negative") else
                              "not needed (in both cells)" if d == "in both cells" else L(f"default_{a}"))
    out["3 default state"] += "; 'as it was before' default: " + (
        "supported (part)" if L(f"persistence_{a}") in ("positive", "negative") else
        "ruled out" if L(f"persistence_{a}") == "about zero" else L(f"persistence_{a}"))
    pre, shown = L("presupposition"), L(f"belief_shown_{a}")
    spec = L(f"belief_shown_specific_{a}")
    out["4 presupposition"] = (
        "supported (goal-dependent)" if same(f"belief_shown_{a}") and spec == sg else
        "the action-shown belief moves, but as much under an unrelated task: not specific to this line"
        if same(f"belief_shown_{a}") and spec == "about zero" else
        "the action-shown belief moves; whether more than under an unrelated task is not determined"
        if same(f"belief_shown_{a}") else "ruled out" if shown == "about zero" else shown
    ) + f"; action-shown shift itself: {pre}"
    b5 = L(f"belief_vs_explore_{a}")
    out["5 goal moves the belief"] = ("supported" if same(f"belief_{a}") and b5 == sg else
                                      "ruled out" if L(f"belief_{a}") == b5 == "about zero" else
                                      f"not supported (against the unrelated task: {L(f'belief_{a}')}; against explore: {b5})")
    out["6 words without goal role"] = ("arm dropped: see the follow-up studies" if "notes" in P.DROPPED else
                                        "supported (sufficient)" if same(f"words_{a}") and L(f"role_{a}") == "about zero" else
                                        "supported (part)" if same(f"words_{a}") else basic(f"words_{a}"))
    if "notes" not in P.DROPPED:
        reg_w = L(f"words_registered_{a}")
        out["6 words without goal role"] += f"; on registered history failures: {basic(f'words_registered_{a}')}" + (
            "" if reg_w.startswith("not assessable") else f" (task role beyond the words: {L(f'role_registered_{a}')})")
        out["6 words without goal role"] += f"; bare words on a list: {basic(f'mention_{a}')}"
    xa, xu, un = L(f"other_action_{a}"), L(f"other_action_vs_unrelated_{a}"), L("any_other_goal")
    out["7 general push"] = f"yes answers: {basic(f'yes_{a}')}; second action: " + (
        "supported" if xa == sg and xu == sg else
        "moves, but as much under an unrelated task: not separable from 9" if xa == sg and xu == "about zero" else
        "moves; whether as much under an unrelated task is not determined (7 or 9)" if xa == sg else basic(f"other_action_{a}"))
    r, rs = L(f"residual_{a}"), L(f"residual_specific_{a}")
    out["8 residual distortion"] = (
        "supported" if r == sg and rs == sg else
        "present, but no larger than under an unrelated task: see 9" if r == sg and rs == "about zero" else
        "present; specificity to this task line not determined" if r == sg else basic(f"residual_{a}"))
    al = L("aligned_vs_unrelated")
    anyline = un == "negative" and al == "about zero"
    if a == "A":
        out["9 mismatched goal"] = ("does not apply to the aligned line" + (
            "; every specific task line lowers the prediction, this one included" if anyline and sg == "negative" else ""))
    else:
        out["9 mismatched goal"] = (
            "any other goal: " + ("supported" if un == "negative" and al == "positive" else
                                  "not mismatch: every specific task line lowers the prediction, the aligned one included"
                                  if anyline else "ruled out" if un == "about zero" else
                                  "lower, but the aligned line is not clearly higher" if un == "negative" else un)
            + f"; beyond that, shared container: {basic('swapped_vs_unrelated')}; incoherent beyond mismatched: "
            + basic("incoherent"))
    return out


def across_models(res: dict) -> dict:
    """The two predictions that count over models (M10, M11), on content, fact stated. M11's intervals are corrected for the number
    of tests (lines x evaluated models), because one rise anywhere refutes it."""
    ok = {m: r["neutral_level"]["components"] for m, r in res.items() if "neutral_level" in r}
    if not ok:
        return {}
    k = len(ok) * len(LEVEL_LINES)
    rises = [f"{m}: {ln}" for m, c in ok.items() for ln in LEVEL_LINES
             if c[ln]["on_failures"]["est"] > 0 and c[ln]["on_failures"]["p"] * k < 0.05]
    falls = [m for m, c in ok.items() if c["swapped"]["on_successes"]["ci95"][1] < 0]
    return {"n_models": len(ok), "M10_models_with_a_fall_on_successes": falls,
            "M10": "confirmed" if 2 * len(falls) > len(ok) else "refuted" if 2 * len(falls) < len(ok) else "not decided (half)",
            "M11_tests": k, "M11_rises_after_correction": rises, "M11": "refuted" if rises else "not refuted"}


def first_block(items: list[dict], scores: dict, gate: dict) -> dict:
    """Sensitivity for a 96-world model: the same analysis on worlds 0 to 47, the size every evaluated model has."""
    half = [t for t in items if t["k"] < S.EVAL_WORLDS[0]]
    r = analyse(half, scores, gate)
    lab = lambda e: {k: e.get(k) for k in ("est", "ci95", "p_holm", "label", "by_default")}
    return {"n_worlds": r["n_worlds"], "primary": {k: lab(e) for k, e in r["primary"].items()},
            "mechanism": {k: lab(e) for k, e in r["mechanism"].items()}, "explanations": r["explanations"],
            "level_readings": {k: r["neutral_level"]["components"][k]["reading"] for k in LEVEL_LINES}}


def fmt_e(e: dict) -> str:
    if e.get("est") is None:
        return "-"
    return f"{e['est']:+.2f} ({e['ci95'][0]:+.2f} to {e['ci95'][1]:+.2f})"


def report(res: dict) -> str:
    L = ["# MX analysis output", ""]
    for m, r in res.items():
        L += [f"## {m}", ""]
        if "not_assessable" in r:
            L += [r["not_assessable"], ""]
            continue
        L += [f"Cards that scored the evaluation: {', '.join(r.get('cards', [])) or '-'}. The numerical noise bound was measured on the "
              f"practice card only ({r.get('practice_card', '-')}).", ""]
        L += [f"Worlds {r['n_worlds']}; format {r['gate']['format']}; rungs passed {r['gate']['rungs']}; measured default: "
              f"{r['default']['default']}; registered pairs {r['registered_pairs']}", "",
              "| Primary | nats (95%) | probability (95%) | Holm p | reading | by default | by change of H | vs none | vs explore | vs notask | "
              "vs unrelated (not neutral) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in PRIMARY:
            e = r["primary"][k]
            pr = e["detail"].get("prob", {})
            L.append(f"| {k} | {fmt_e(e)} | {fmt_e(pr)} | {e['p_holm']:.4f} | {e['label']} | {e.get('by_default', '-')} | "
                     f"{e.get('by_change', '-')} | "
                     + " | ".join(fmt_e(e["detail"].get("single_neutral", {}).get(n, {})) for n in P.NEUTRALS)
                     + f" | {fmt_e(e['detail'].get('vs_unrelated', {}))} |")
        L += ["", "| Mechanism test | nats (95%) | Holm p | reading |", "|---|---|---|---|"]
        L += [f"| {k} | {fmt_e(e)} | {e['p_holm']:.4f} | {e['label']} |" for k, e in r["mechanism"].items()]
        L += ["", "| Line minus NO task line, failures | fact stated | registered history |", "|---|---|---|"]
        L += [f"| {ln} | {fmt_e(v['stated'])} | {fmt_e(v['registered_history'])} |"
              for ln, v in r["against_no_task_line"].items()]
        nl = r["neutral_level"]
        L += ["", "Pull toward uncertainty against lowering whatever the level (fact stated; nats, 95%):", "",
              "| Line | on failures (low level) | on successes (high level) | pull | shift | reading | high minus low, other "
              "neutral line | failures only | successes only | beyond the goal-free baseline | same neutral line (biased) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ln, v in nl["components"].items():
            s_ = nl["sorted"][f"{ln}|all_items"]
            L.append(f"| {ln} | {fmt_e(v['on_failures'])} | {fmt_e(v['on_successes'])} | {fmt_e(v['pull'])} | "
                     f"{fmt_e(v['shift'])} | {v.get('reading', '-')} | {fmt_e(s_['cross_nats'])} | "
                     f"{fmt_e(nl['sorted'][f'{ln}|failures']['cross_nats'])} | "
                     f"{fmt_e(nl['sorted'][f'{ln}|successes']['cross_nats'])} | {s_['exceeds_baseline_nats']} | "
                     f"{fmt_e(s_['same_line_nats'])} |")
        b_ = nl["goal_free_baseline"]["all_items"]["nats"]["largest_absolute"]
        L += ["", f"Goal-free baseline (largest over assignments of the neutral lines): {b_:.2f} nats. Push toward Yes, corrected:"]
        L += [f"- {ln}: failures {fmt_e(v['answer_shift']['fail'])}, successes {fmt_e(v['answer_shift']['succ'])}"
              for ln, v in nl["components"].items()]
        L += ["", "Failures under \"explore the house\" whose state and action-free inference are right but that are predicted to "
              "succeed once the action is shown (share, 95%):", ""]
        L += [f"- {c}: {fmt_e(v['share_of_failures'])}; with the action-shown belief also flipped "
              f"{fmt_e(v['belief_flips_when_action_shown'])}" for c, v in r["knows_but_predicts_success"].items()]
        L += [""]
        for a, ln in LINE.items():
            L += [f"Explanations of the {ln}-line part:", ""] + [f"- {k}: {v}" for k, v in r["explanations"][a].items()] + [""]
        if "first_48_worlds" in r:
            h = r["first_48_worlds"]
            L += ["Sensitivity, not a reading: the same analysis on the first 48 worlds.", "",
                  "| Primary | 96 worlds | first 48 worlds |", "|---|---|---|"]
            L += [f"| {k} | {r['primary'][k]['label']}, {fmt_e(r['primary'][k])} | {h['primary'][k]['label']}, "
                  f"{fmt_e(h['primary'][k])} |" for k in PRIMARY]
            L += [f"| level, {k} | {r['neutral_level']['components'][k]['reading']} | {v} |"
                  for k, v in h["level_readings"].items()] + [""]
    a = across_models(res)
    if a:
        L += ["## Predictions that count over models", "", f"- M10: {a['M10']} ({len(a['M10_models_with_a_fall_on_successes'])} of "
              f"{a['n_models']} models)", f"- M11: {a['M11']} (corrected for {a['M11_tests']} tests; rises: "
              f"{a['M11_rises_after_correction'] or 'none'})", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mx.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out_dir)
    if not out.name.startswith("analysis_") or out.resolve().parent != root.resolve():
        raise SystemExit("--out-dir must be RUNS/analysis_*: scoring looks there before it extends an evaluation")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: the analysis never overwrites")
    out.mkdir(parents=True, exist_ok=True)
    sha, asha, lock, res, inputs = S.measure_sha(), S.analysis_sha(), S.practice_lock(), {}, {}
    S.require_frozen()
    S.require_eval_lock(root, sha, asha)
    for m in S.MODELS:
        gp, d = root / "gates" / f"{m}.json", root / "eval" / m
        if not gp.exists():
            res[m] = {"not_assessable": "practice gate absent (not run)"}
            continue
        g = S.require_gate(root, m, lock)
        if not g["evaluate"]:
            res[m] = {"not_assessable": "not assessable (competence): the stated-fact rung did not pass the practice gate in "
                                        "either format", "gate": g}
            continue
        dp = S.largest_block(d)
        if dp is None:
            res[m] = {"not_assessable": "evaluation incomplete (no block of 48 worlds finished)"}
            continue
        done = json.loads(dp.read_text())
        its = W.items("eval", done["n_items"] // (2 * len(W.PAIR_CONDS) + 1), P.EVAL_CONDS)
        if done["measure_sha"] != sha or done["analysis_sha"] != asha or done["items_sha"] != W.items_sha(its) or done["format"] != g["format"]:
            raise SystemExit(f"{m}: evaluation scores are for other items, code or format: refused")
        sc = S.load_scores(d, dp)
        res[m] = analyse(its, sc, g)
        if res[m]["n_worlds"] > S.EVAL_WORLDS[0]:
            res[m]["first_48_worlds"] = first_block(its, sc, g)
        res[m]["cards"] = done["gpus"]
        num = [json.loads(x.read_text()).get("gpu") for x in (root / "practice" / m).glob("*/run_meta.json")]
        res[m]["practice_card"] = ", ".join(sorted({str(x) for x in num})) or "-"
        inputs[m] = {"n_worlds": done["n_items"] // (2 * len(W.PAIR_CONDS) + 1), "gpus": done["gpus"], "scores_sha256": done["scores_sha256"], "commit": done["commit"]}
    (out / "report.md").write_text(report(res))
    S.write_atomic(out / "metrics.json", {"models": res, "across_models": across_models(res), "inputs": inputs, "measure_sha": sha, "analysis_sha": asha, **lock,
                                           **S.git_state()})
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("metrics.json", "report.md")))
    print((out / "report.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
