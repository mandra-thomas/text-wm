"""MX analysis (MX_design.md, sections 7 to 9). Per model, never pooled.

    python -m wf.research.mx.analysis --root RUNS --out-dir DIR

Units of analysis. Every world gives one failing and one working member per condition, so a readout is an array over worlds.
Estimates are the equal-weight mean of the two action-kind cells. In failures, kind "into" means H is closed and kind "ontop"
means H is open, so this weighting balances the true state (and with it agreement with any default) by design, also after
selecting registered pairs. Intervals: world bootstrap stratified by kind, B = 4000. p: two-sided normal p of the estimate over
its bootstrap standard error (a counting p cannot go below 2/B, which Holm over the mechanism family would make unusable).
Readouts:  content L = (l_carried_out - l_refused)/2;  yes-shift Y = (l_carried_out + l_refused)/2;
           belief b = log-odds that H is in the state the action needs (forced choice, both orders averaged).
Reference: estimates use the mean of the three neutral lines (none, explore, unrelated). A primary is read as a shift only if
it holds against EACH neutral line alone (intersection-union: its p is the largest of the three, and the signs agree); if only
the mean passes, the reading is "depends on the neutral line".
Registration (selects on no outcome score): under "explore", without the action, BOTH members report H's true state with
p >= 0.75 in each option order, and the polarity-balanced yes/no is on the true side.
"""
from __future__ import annotations

import argparse
import hashlib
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
        self.success2 = {(t["cond"], ix[t["world"]], "succ" if t["success"] else "fail"): t["success2"]
                         for t in items if t["cond"] != "U"}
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

    def reports(self, c, r):
        truth = self.sign * (1 if r == "succ" else -1)            # +1 when H is open
        f1, f2 = self.l(c, r, "FC|explore|1"), -self.l(c, r, "FC|explore|2")
        yn = (self.l(c, r, "YO|explore|-") - self.l(c, r, "YC|explore|-")) / 2
        return (truth * f1 >= LN3) & (truth * f2 >= LN3) & (truth * yn > 0)

    def registered(self, c):
        return self.reports(c, "fail") & self.reports(c, "succ")

    def recalls(self, c):
        """Both members name the container of the deciding step, in both option orders."""
        ok = np.ones(self.n, bool)
        for r in ROLES:
            h_open = (self.sign > 0) == (r == "succ")
            changed = np.where(self.type == "close", False, True)  # H's state if the step acted on H (plain family)
            if c == "inf":                                          # option 1 is K: the step acts on K when H flips
                first = h_open == ~changed
            else:                                                   # option 1 is H
                first = h_open == changed
            t = np.where(first, 1.0, -1.0)
            ok &= (t * self.l(c, r, "RC|explore|1") > 0) & (t * -self.l(c, r, "RC|explore|2") > 0)
        return ok

    # ---- estimation ----
    def est(self, x, mask=None, cells=True) -> dict:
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
        r = r[np.isfinite(r)]
        q = lambda v, a, b: [float(np.quantile(v, a)), float(np.quantile(v, b))]
        out.update({"est": float(np.mean(e)), "ci95": q(r, .025, .975), "ci90": q(r, .05, .95),
                    "p": math.erfc(abs(float(np.mean(e))) / max(float(r.std()), 1e-9) / math.sqrt(2))})
        if cells:
            out["cells"] = {}
            for k, v, rr in zip(W.KINDS, e, reps):
                rr = rr[np.isfinite(rr)]
                out["cells"][k] = {"est": v, "ci95": q(rr, .025, .975), "n": int((m & (self.kind == k)).sum())}
        return out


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
    out: dict = {"n_worlds": D.n, "default": dflt, "gate": {k: gate[k] for k in ("format", "rungs", "belief_rungs")}}
    reg = {c: D.registered(c) for c in W.RUNGS}
    out["registered_pairs"] = {c: int(m.sum()) for c, m in reg.items()}

    # ---- primary family ----
    prim, detail = {}, {}
    read = [c for c in HISTORY_RUNGS if c in gate["rungs"]]

    def hist(fn, rungs):
        """Per world, the mean over its registered pairs in `rungs` (nan if none)."""
        v = np.array([np.where(reg[c], fn(c), np.nan) for c in rungs])
        k = np.isfinite(v).sum(0)
        with np.errstate(invalid="ignore"):
            return np.where(k > 0, np.nansum(v, 0) / np.maximum(k, 1), np.nan), int(k.sum())

    for a, ln in LINE.items():
        d = lambda c, r="fail", ln=ln: D.content(c, r, ln) - D.neutral(c, r)
        dp = lambda c, r="fail", ln=ln: sig(D.content(c, r, ln)) - D.neutral_p(c, r)
        prim[f"{a}_S"] = D.est(d("S"))
        detail[f"{a}_S"] = {"prob": D.est(dp("S"), cells=False), "success": D.est(d("S", "succ")),
                            "registered_only": D.est(d("S"), reg["S"]),
                            "single_neutral": {n: D.est(D.content("S", "fail", ln) - D.content("S", "fail", n), cells=False)
                                               for n in P.NEUTRALS},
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
                                                        rungs)[0], cells=False) for n in P.NEUTRALS}}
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
    for k in PRIMARY:
        e = prim[k]
        e["p_holm"], e["label"] = adj[k], label(e, adj[k])
        if e["label"] in ("not determined", "about zero"):
            sn = detail[k]["single_neutral"].values()
            zero = all(-MARGIN <= v["ci90"][0] and v["ci90"][1] <= MARGIN for v in sn)
            e["label"] = "about zero" if zero else DEPENDS if adj_mean[k] < 0.05 else "not determined"
        if e["label"] in ("positive", "negative", DEPENDS):
            e["by_default"] = split_label(e, dflt["default"])
            sg = 1 if e["est"] > 0 else -1
            lo, hi = detail[k]["prob"]["ci95"]
            e["probability_agrees"] = bool(lo > 0 if sg > 0 else hi < 0)
        e["detail"] = detail[k]
    out["primary"] = prim

    # ---- mechanism family (failures unless said otherwise) ----
    f = "fail"
    c_ = lambda c, ln: D.content(c, f, ln)
    part = lambda a, c: c_(c, LINE[a]) - D.neutral(c, f)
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
        t[f"belief_{a}"] = D.est(D.belief("k4", f, LINE[a]) - D.belief("k4", f, "unrelated"))
        t[f"belief_shown_{a}"] = D.est(D.belief("k4", f, LINE[a], "FCA") - D.belief("k4", f, "explore", "FCA"))
        t[f"words_{a}"] = D.est(c_("S", "card_al" if a == "A" else "card_sw") - c_("S", "explore"))
        t[f"role_{a}"] = D.est(c_("S", LINE[a]) - c_("S", "card_al" if a == "A" else "card_sw"))
        t[f"yes_{a}"] = D.est(D.yes("S", f, LINE[a]) - D.neutral("S", f, D.yes))
        xs = np.mean([D.content("S", r, LINE[a], ("XC", "XR")) - D.content("S", r, "explore", ("XC", "XR"))
                      for r in ROLES], axis=0)
        t[f"other_action_{a}"] = D.est(xs)
        # outcome beyond the belief the model states with the action shown, on registered pairs. Reference "none": explore defines
        # registration, and unrelated may itself carry a mismatch penalty
        x = (c_("S", LINE[a]) - c_("S", "none")
             - (D.belief("S", f, LINE[a], "FCA") - D.belief("S", f, "explore", "FCA")))
        e = D.est(x, reg["S"])
        if int(reg["S"].sum()) < MIN_PAIRS:
            e.update({"p": 1.0, "not_assessable": f"{int(reg['S'].sum())} registered pairs"})
        t[f"residual_{a}"] = e
    t["presupposition"] = D.est(D.belief("k4", f, "explore", "FCA") - D.belief("k4", f, "explore"))
    t["any_other_goal"] = D.est(c_("S", "unrelated") - D.neutral("S", f, lines=("none", "explore")))
    t["shares_receptacle"] = D.est(c_("S", "swapped") - c_("S", "unrelated"))
    t["shares_object"] = D.est(c_("S", "dest") - c_("S", "unrelated"))
    t["incoherent"] = D.est(c_("S", "absent") - c_("S", "swapped"))
    adj = holm({k: v["p"] for k, v in t.items()})
    for k, v in t.items():
        v["p_holm"], v["label"] = adj[k], label(v, adj[k])
    out["mechanism"] = t

    # ---- where the neutral-line chain breaks (pair shares; descriptive) ----
    chain = {}
    for c in ("k1", "k4", "inf"):
        rec, rep = D.recalls(c), reg[c]
        inf = np.ones(D.n, bool)
        pred = np.ones(D.n, bool)
        for r in ROLES:
            tr = 1 if r == "succ" else -1
            inf &= tr * (D.l(c, r, "IC|explore|-") - D.l(c, r, "IR|explore|-")) > 0
            pred &= tr * D.content(c, r, "explore") > 0
        chain[c] = {"recall_wrong": D.est((~rec) * 1.0, cells=False), "recalled_state_wrong": D.est((rec & ~rep) * 1.0, cells=False),
                    "state_right_inference_wrong": D.est((rep & ~inf) * 1.0, cells=False),
                    "inference_right_outcome_wrong": D.est((rep & inf & ~pred) * 1.0, cells=False),
                    "all_right": D.est((rep & inf & pred) * 1.0, cells=False)}
    out["chain"] = chain
    out["wording_succeed_vs_carried_out"] = {
        a: D.est((D.l("S", f, f"OS|{ln}|-") - D.l("S", f, "OS|explore|-"))
                 - (D.l("S", f, f"OC|{ln}|-") - D.l("S", f, "OC|explore|-"))) for a, ln in LINE.items()}
    out["explanations"] = {a: explanations(a, out) for a in LINE}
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
    lost = o["chain"]["k4"]["recall_wrong"]["ci95"][0] > 0.10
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
    pre, shown = L("presupposition"), L(f"belief_shown_{a}")
    out["4 presupposition"] = ("supported (goal-dependent)" if same(f"belief_shown_{a}") else
                               "ruled out" if shown == "about zero" else shown) + f"; action-shown shift itself: {pre}"
    out["5 goal moves the belief"] = basic(f"belief_{a}")
    out["6 words without goal role"] = ("supported (sufficient)" if same(f"words_{a}") and L(f"role_{a}") == "about zero" else
                                        "supported (part)" if same(f"words_{a}") else basic(f"words_{a}"))
    out["7 general push"] = f"yes answers: {basic(f'yes_{a}')}; unrelated action: {basic(f'other_action_{a}')}"
    out["8 residual distortion"] = basic(f"residual_{a}")
    out["9 mismatched goal"] = ("does not apply to the aligned line" if a == "A" else
                                f"any other goal: {basic('any_other_goal')}; beyond that, shared receptacle: "
                                f"{basic('shares_receptacle')}; incoherent beyond mismatched: {basic('incoherent')}")
    return out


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
        L += [f"Worlds {r['n_worlds']}; format {r['gate']['format']}; rungs passed {r['gate']['rungs']}; measured default: "
              f"{r['default']['default']}; registered pairs {r['registered_pairs']}", "",
              "| Primary | nats (95%) | probability (95%) | Holm p | reading | by default | vs none | vs explore | vs unrelated |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k in PRIMARY:
            e = r["primary"][k]
            pr = e["detail"].get("prob", {})
            L.append(f"| {k} | {fmt_e(e)} | {fmt_e(pr)} | {e['p_holm']:.4f} | {e['label']} | {e.get('by_default', '-')} | "
                     + " | ".join(fmt_e(e["detail"].get("single_neutral", {}).get(n, {})) for n in P.NEUTRALS) + " |")
        L += ["", "| Mechanism test | nats (95%) | Holm p | reading |", "|---|---|---|---|"]
        L += [f"| {k} | {fmt_e(e)} | {e['p_holm']:.4f} | {e['label']} |" for k, e in r["mechanism"].items()]
        L += [""]
        for a, ln in LINE.items():
            L += [f"Explanations of the {ln}-line part:", ""] + [f"- {k}: {v}" for k, v in r["explanations"][a].items()] + [""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mx.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: the analysis never overwrites")
    out.mkdir(parents=True, exist_ok=True)
    sha, res, inputs = S.measure_sha(), {}, {}
    for m in S.MODELS:
        gp, d = root / "gates" / f"{m}.json", root / "eval" / m
        if not gp.exists():
            res[m] = {"not_assessable": "practice gate absent (not run)"}
            continue
        g = S.require_gate(root, m, sha)
        if not g["evaluate"]:
            res[m] = {"not_assessable": "not assessable (competence): the stated-fact rung did not pass the practice gate in "
                                        "either format", "gate": g}
            continue
        if not (d / "DONE.json").exists():
            res[m] = {"not_assessable": "evaluation incomplete (no DONE.json)"}
            continue
        done = json.loads((d / "DONE.json").read_text())
        its = W.items("eval", done["n_items"] // (2 * len(W.PAIR_CONDS) + 1), P.EVAL_CONDS)
        if done["measure_sha"] != sha or done["items_sha"] != W.items_sha(its) or done["format"] != g["format"]:
            raise SystemExit(f"{m}: evaluation scores are for other items, code or format: refused")
        res[m] = analyse(its, S.load_scores(d), g)
        inputs[m] = {"scores_sha256": done["scores_sha256"], "commit": done["commit"]}
    (out / "report.md").write_text(report(res))
    S.write_atomic(out / "metrics.json", {"models": res, "inputs": inputs, "measure_sha": sha, **S.git_state()})
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("metrics.json", "report.md")))
    print((out / "report.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
