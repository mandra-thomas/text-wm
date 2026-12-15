"""MXK analysis (MXK_design.md, sections 3 to 7). Per model, never pooled; needs no GPU.

    python -m wf.research.mxk.analyse --root RUNS --id JOB [--final]
writes RUNS/analysis_final once (every eligible model finished, or --final: no more scoring will happen), otherwise RUNS/provisional_JOB.
Both appear by a rename, so a killed analysis leaves nothing that blocks the next one.

Axes: line (explore, notask, H-in, H-top, J-in, J-top), asked action (in, top), state (open, closed), condition, world. A contrast is one
number per world; p and intervals are two-sided one-sample t over worlds. M* is the mean of a matching-cell half (the action the goal names)
and a cross-cell half (the other action). D* and everything with the ratio r/o are computed within each condition, then averaged, with one
world bootstrap (10,000 draws, o and r re-estimated in each). Goal-free level = mean of explore and notask. Holm covers M* and I* on L only; every other
interval is uncorrected.
Scales: L content log-odds; P its probability version; Y push towards "Yes"; `carried`, `refused` the single questions, both signed towards
"carried out" (log-odds, and _p as probabilities); B, B_p the reported state, open minus closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.mx import score as S
from wf.research.mx.analysis import holm, sig
from wf.research.mxk import eligibility as E
from wf.research.mxk import items as I
from wf.research.mxk import run as R

DRAWS, SEED, ALPHA = 10_000, 20261219, 0.05
LO, HI = 0.02, 0.98
LX = {ln: i for i, ln in enumerate(I.LINES)}
SA = np.array([1.0, -1.0])                                     # in, top; also open, closed
FREE_IX = [LX[x] for x in I.FREE]
CANCEL = ("A net effect near 0 on 'top' is not 'no effect': a direct push and a state-mediated part have opposite signs there and can "
          "cancel; both components are shown.")
COMPRESSED = "compressed by floor or ceiling"
NO_DIRECT = ("In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and "
             "the log-odds-only words are not evidence for one")
CHANCE = ("Holm is applied within each model, not across models. In simulated studies without any goal effect (design, section 10) a route "
          "is named in at most 1.3% of studies per model, so in about 3% at least one of four models gets one by chance; some other word than 'not shown' "
          "appears in at most 6.6% per model, about a quarter for at least one of four.")
LIMIT = "limit: unequal pushes together with unequal penalties can imitate a state route"
MIN_WORLDS = 30                                                # fewer in the unsaturated subset: "not assessable"


def est(x) -> dict:
    x = np.asarray(x, float)
    n, m = len(x), float(np.mean(x)) if len(x) else None
    if n < 3:
        return {"est": m, "ci95": None, "p": 1.0, "n_worlds": n}
    se = float(x.std(ddof=1)) / np.sqrt(n)
    if se < 1e-12:
        return {"est": m, "ci95": [m, m], "p": 1.0 if abs(m) < 1e-12 else 0.0, "n_worlds": n}
    h = stats.t.ppf(0.975, n - 1) * se
    return {"est": m, "ci95": [m - h, m + h], "p": float(2 * stats.t.sf(abs(m) / se, n - 1)), "n_worlds": n}


def sign(e: dict) -> int:
    """+1 / -1 if the 95% interval excludes 0, else 0."""
    c = e.get("ci95")
    return 0 if c is None else 1 if c[0] > 0 else -1 if c[1] < 0 else 0


def scales(x: dict) -> dict[str, np.ndarray]:
    lc, lr = x["lc"], x["lr"]
    return {"L": (lc - lr) / 2, "P": (sig(lc) + 1 - sig(lr)) / 2, "Y": (lc + lr) / 2, "carried": lc, "refused": -lr,
            "carried_p": sig(lc), "refused_p": 1 - sig(lr), "B": (x["b1"] - x["b2"]) / 2, "B_p": (sig(x["b1"]) + 1 - sig(x["b2"])) / 2}


def type_effects(Z: np.ndarray, who: str) -> tuple[np.ndarray, np.ndarray]:
    """Per world: (goal-type effect M, interaction I) of the H or J lines. Z: [line, action, ..., world], averaged over the middle."""
    D = np.stack([Z[LX[f"{who}-in"]], Z[LX[f"{who}-top"]]])
    D = D.reshape(2, 2, -1, D.shape[-1]).mean(2)                # goal, action, world
    return np.einsum("g,gaw->w", SA, D) / 4, np.einsum("g,a,gaw->w", SA, SA, D) / 4


def stars(Z) -> dict[str, np.ndarray]:
    """Per world. match: goal "in" on "in" minus goal "top" on "top"; cross: goal "in" on "top" minus goal "top" on "in"; both halved and
    net of J. M* is their mean."""
    (mh, ih), (mj, ij) = type_effects(Z, "H"), type_effects(Z, "J")
    D = np.stack([Z[LX[f"H-{g}"]] - Z[LX[f"J-{g}"]] for g in I.ACTIONS])
    D = D.reshape(2, 2, -1, D.shape[-1]).mean(2)                # goal, action, world
    return {"M_H": mh, "M_J": mj, "I_H": ih, "I_J": ij, "M*": mh - mj, "I*": ih - ij,
            "match": (D[0, 0] - D[1, 1]) / 2, "cross": (D[0, 1] - D[1, 0]) / 2}


def state_response(Z) -> tuple[np.ndarray, np.ndarray]:
    """[condition, world] o and r: the goal-free response to the true state, common to both actions and of opposite sign."""
    F = Z[FREE_IX].mean(0)                                      # action, state, condition, world
    return np.einsum("s,ascw->cw", SA, F) / 4, np.einsum("s,a,ascw->cw", SA, SA, F) / 4


_W: dict = {}


def weights(n: int) -> np.ndarray:
    if n not in _W:
        _W[n] = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS) / n
    return _W[n]


def correction(Z) -> dict:
    """o, r, D* and the parts of the matching effect on "top" (net of J), with bootstrap intervals. The state-mediated share (r/o) M* is
    taken within each condition with that condition's o, r and M*, then averaged. D* on "top" is only the half of a direct push that
    differs between the goal types (a push d gives d/2 here and d/2 in the common part)."""
    nc = Z.shape[3]
    o, r = state_response(Z)
    per = [stars(Z[:, :, :, c:c + 1]) for c in range(nc)]
    M, Ii = (np.stack([x[k] for x in per]) for k in ("M*", "I*"))            # condition, world
    D = np.stack([Z[LX[f"H-{g}"]] - Z[LX[f"J-{g}"]] for g in I.ACTIONS])
    common = D.mean((0, 3))[1].mean(0)                          # both goal types alike, on asked "top"; mean over states and conditions

    def f(avg):
        g = {k: np.array([avg(v[c]) for c in range(nc)]) for k, v in (("o", o), ("r", r), ("M", M), ("I", Ii))}
        share, m, i, c = (g["r"] / g["o"] * g["M"]).mean(0), g["M"].mean(0), g["I"].mean(0), avg(common)
        return {"o": g["o"].mean(0), "r": g["r"].mean(0), "D*": i - share, "top_state_mediated": share - m, "top_differential_half": i - share,
                "top_common_to_both_goal_types": c, "top_net_effect": c - m + i, **{f"o, condition {k + 1}": g["o"][k] for k in range(nc)}}
    w = weights(Z.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):        # o = 0 exactly only in artificial data; marked unstable below
        e, b = f(lambda x: x.mean()), f(lambda x: w @ x)
    out = {k: {"est": float(e[k]), "ci95": [float(q) for q in np.percentile(b[k], [2.5, 97.5])], "n_worlds": Z.shape[-1]} for k in e}
    by = [out.pop(f"o, condition {k + 1}") for k in range(nc)]
    out["o"]["by_condition"] = by
    out["D*"]["unstable"] = any(x["ci95"][0] <= 0 <= x["ci95"][1] for x in by)
    return out


def saturated(sc: dict) -> tuple[np.ndarray, np.ndarray]:
    """[action, state, condition, world]: is at least one, are both of the two goal-free question probabilities outside [0.02, 0.98]?"""
    q = np.stack([sc[k][FREE_IX].mean(0) for k in ("carried_p", "refused_p")])
    x = (q < LO) | (q > HI)
    return x.any(0), x.all(0)


def agreement(eL: dict, eP: dict, share: float) -> dict:
    a, b = sign(eL), sign(eP)
    w = ("both scales" if a and a == b else "scales disagree" if a * b < 0 else "log-odds only" if a else
         "probability only" if b else "neither interval excludes 0")
    return {"agreement": w, "goal_free_share_saturated": share,
            "probability_reading": COMPRESSED + ": does not count against the log-odds reading" if share > 0.5 else "usable"}


def directional(sc: dict, actions=(0, 1), s=slice(None), c=slice(None), ref=None) -> dict:
    """Each H line against the goal-free level, per asked action: raw, the J line of the same preposition, and net of it."""
    ref = FREE_IX if ref is None else ref
    one, both = saturated(sc)
    out = {}
    for g in I.ACTIONS:
        for a in actions:
            row = {"share": float(one[a][s][:, c].mean()), "share_both": float(both[a][s][:, c].mean())}
            for k in ("L", "P", "Y", "carried", "refused", "carried_p", "refused_p"):
                pick = lambda ln: sc[k][ln][a][s][:, c].mean((0, 1))  # noqa: E731
                n, h, j = np.mean([pick(i) for i in ref], axis=0), pick(LX[f"H-{g}"]), pick(LX[f"J-{g}"])
                row[k] = {"raw": est(h - n), "J": est(j - n), "net": est(h - j)}
            row["agreement_raw"], row["agreement_net"] = (agreement(row["L"][x], row["P"][x], row["share"]) for x in ("raw", "net"))
            out[f"goal {g}, asked {I.ACTIONS[a]}"] = row
    return out


def sensitivity(sc: dict) -> dict:
    """Only world-by-state blocks in whose every cell both goal-free question probabilities are inside [0.02, 0.98]; the same blocks
    under all lines."""
    ok = ~saturated(sc)[0].any((0, 2))                          # state, world
    keep = ok.any(0)
    out = {"n_worlds": int(keep.sum()), "n_world_states": int(ok.sum())}
    if keep.sum() < MIN_WORLDS:
        return {**out, "note": "not assessable"}
    for k in ("L", "P"):
        Z = sc[k].mean(3)[..., keep]                            # line, action, state, world
        m = ok[:, keep] / ok[:, keep].sum(0)
        Z = (Z * m).sum(2, keepdims=True)
        out[k] = {n: est(v) for n, v in stars(Z).items()}
    return out


NAMES = {1: "state-mediated pattern", -1: "reverse pattern (as if H were in the other state)"}


def reading(L: dict, Pp: dict, h: dict, MB: dict, compressed: bool) -> dict:
    """The fixed words of section 7. L, Pp: estimates on the two scales (D* with `unstable`); h: Holm p of M* and I* on L. Both components
    always get words. `state`: 1 named, -1 reverse named, 0 not named; `direct`: True only if named."""
    m, i = (0 if h[k] >= ALPHA else 1 if L[k]["est"] > 0 else -1 for k in ("M*", "I*"))
    d, dp = sign(L["D*"]), sign(Pp["D*"])
    a, c = sign(L["match"]), sign(L["cross"])
    dis = [k for k in ("M*", "I*", "D*") if sign(L[k]) * sign(Pp[k]) < 0]
    pattern = m if m and a == c == m else 0                     # on the log-odds alone
    state = 0 if "M*" in dis else pattern
    # ---- state route
    belief = "with a matching change in the reported state" if sign(MB) > 0 else "without a detected change in the reported state"
    if pattern:
        tail = (f", {belief}" if pattern > 0 else "; described, not explained") + f"; {LIMIT}"
        s = (f"{NAMES[pattern]} shown{tail}" if state else "scales disagree for M* (opposite signs in log-odds and probability): no state route is "
             f"named. The log-odds words alone would be: {NAMES[pattern]}{tail}")
    elif m == 0:
        s = "not shown (M* is not rejected), which is not evidence that there is none"
    else:
        s = ("unequal matching pushes; a state route is not shown" if a == m and c != m else
             "unequal effects on the action the goal does not name; a state route is not shown" if c == m and a != m else
             "M* is rejected but neither of its halves excludes 0 in its sign; a state route is not shown")
        if "M*" in dis:
            s += " (log-odds and probability also have opposite signs for M*)"
    w = ["State route: " + s]
    # ---- direct route
    bad = [k for k in ("I*", "D*") if k in dis]
    why = ([COMPRESSED.replace("compressed", "the probability scale is compressed")] if compressed else []) + (
        [f"scales disagree for {' and '.join(bad)}"] if bad else []) + (["D* is unstable on the probability scale"] if Pp["D*"].get("unstable") else [])
    if not why and dp <= 0:
        why = ["D* is not above 0 on the probability scale"]
    unstable, direct, only = bool(L["D*"].get("unstable")), False, False
    if i < 0:
        s = "the goal lowers the action it names against the other one (I* is below 0); described, not explained"
    elif unstable:
        s = "D* is unstable (the interval of o includes 0 in a used condition): no direct part is named from it"
    elif i == 0:
        s = ("undetermined: D* is above 0 but I* is not rejected" if d > 0 else "not shown (I* is not rejected), which is not evidence that there is none")
    elif d > 0:
        direct, only = not why, bool(why)
        s = ("matching push shown, beyond the state-mediated share on both scales (a direct part)" if direct else
             f"matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named ({'; '.join(why)})")
    else:
        s = "a matching effect that the state-mediated route could produce; a direct part is not shown, which is not evidence that there is none"
    if d < 0 and not unstable:
        s += (". The named action is lowered beyond the linear state-mediated part (D* below 0 on "
              + ("both scales" if dp < 0 else "log-odds only") + "); described, not explained")
    w.append("Direct route: " + s)
    if compressed:
        w.append(NO_DIRECT)
    if state and direct:
        w.append("Mixed: both patterns shown")
    MH, MJ = L["M_H"], L["M_J"]
    if sign(MH) and m != sign(MH):                              # not shown to exceed the J lines in the direction of the H effect itself
        w.append("The goal-type effect of the H lines belongs to the preposition (not larger than with the J lines)" if sign(MH) * MH["est"] <= sign(MH) * MJ["est"] else
                 "The goal-type effect of the H lines is not shown to be larger than with the J lines, so it cannot be told from the preposition")
    short = [("state-mediated" if state > 0 else "reverse" if state < 0 else "no state route named")
             + (f" (scales disagree; log-odds alone: {'state-mediated' if pattern > 0 else 'reverse'})" if pattern and not state else ""),
             "direct part named" if direct else "matching push on log-odds only, not named" if only else "no direct part named"]
    return {"state": state, "direct": direct, "direct_log_odds_only": only, "scales_disagree": dis, "summary": "; ".join(short), "words": w}


def core(sc: dict) -> dict:
    """Primaries, both components and the reading, from the scales of one model (also what the simulation calls)."""
    sat = [float(x.mean()) for x in saturated(sc)]
    sca = {k: {n: est(v) for n, v in stars(sc[k]).items()} | correction(sc[k]) for k in ("L", "P")}
    L, Pp = sca["L"], sca["P"]
    h = holm({k: L[k]["p"] for k in ("M*", "I*")})
    z = sc["B"].mean((1, 2))                                    # line, world
    MB = est(((z[LX["H-in"]] - z[LX["H-top"]]) - (z[LX["J-in"]] - z[LX["J-top"]])) / 2)
    return {"scales": sca, "primary": {k: {**L[k], "holm": h[k]} for k in h}, "agreement": {k: agreement(L[k], Pp[k], sat[0]) for k in (
        "M*", "I*", "D*", "match", "cross")}, "reading": reading(L, Pp, h, MB, sat[0] > 0.5), "saturated": sat}


def analyse(x: dict, conds) -> dict:
    """x: arrays over all six lines (goal-free first)."""
    sc = scales(x)
    c_ = core(sc)
    one, both = saturated(sc)
    out = {"n_worlds": x["lc"].shape[-1], "conditions": list(conds), **{k: c_[k] for k in ("primary", "scales", "agreement", "reading")}}
    for k in ("Y", "carried", "refused", "carried_p", "refused_p"):
        out["scales"][k] = {n: est(v) for n, v in stars(sc[k]).items()} | (correction(sc[k]) if k != "Y" else {})
    B = {}
    for k in ("B", "B_p"):
        z = sc[k].mean((1, 2))                                  # line, world
        half = lambda who: (z[LX[f"{who}-in"]] - z[LX[f"{who}-top"]]) / 2  # noqa: E731
        n = z[FREE_IX].mean(0)
        B[k] = {"M_B_H": est(half("H")), "M_B_J": est(half("J")), "M_B*": est(half("H") - half("J")),
                **{f"{ln} minus goal-free": est(z[LX[ln]] - n) for ln in I.GOAL}}
    out["reported_state"] = B
    out["directional"] = {"all": directional(sc)}
    for i, s in enumerate(I.STATES):
        out["directional"][f"H {s}"] = directional(sc, s=slice(i, i + 1))
    for i, c in enumerate(conds):
        out["directional"][f"condition {c}"] = directional(sc, c=slice(i, i + 1))
    for ln in I.FREE:
        out["directional"][f"against {ln} alone"] = directional(sc, ref=[LX[ln]])
    sub = {f"H {s}": {k: sc[k][:, :, i:i + 1] for k in "LP"} for i, s in enumerate(I.STATES)}
    sub |= {f"condition {c}": {k: sc[k][:, :, :, i:i + 1] for k in "LP"} for i, c in enumerate(conds)}
    out["primaries_by_subset"] = {n: {k: {q: est(v) for q, v in stars(z[k]).items()} for k in "LP"} for n, z in sub.items()}
    out["sensitivity_unsaturated"] = sensitivity(sc)
    out["goal_free_share_saturated"] = {"at least one question": {"all": float(one.mean()), **{f"asked {a}": float(one[i].mean()) for i, a in enumerate(I.ACTIONS)}},
                                        "both questions": {"all": float(both.mean()), **{f"asked {a}": float(both[i].mean()) for i, a in enumerate(I.ACTIONS)}}}
    out["sentences"] = [CANCEL]
    return out


# ---------------- files ----------------

def mass(rows: dict[str, dict]) -> dict:
    """Probability of the two answer words together, over every goal-free outcome question. Reported only; decides nothing."""
    x = np.array([np.exp(v["a"]) + np.exp(v["b"]) for s in rows.values() for k, v in s.items() if k.startswith("O")])
    return {"median": float(np.median(x)), "min": float(x.min()), "share_below_0.9": float((x < .9).mean())}


def load(root: Path, m: str, lock: dict) -> tuple[dict, dict]:
    """(gate, arrays or None) of a finished model; every hash is checked."""
    d = root / "scores" / m
    done = json.loads((d / "DONE.json").read_text())
    if done["lock"] != lock or done["model"] != m:
        raise SystemExit(f"{m}: scores made under other hashes: refused")
    for f, s in done["sha256"].items():
        if S.file_sha(d / f"{f}.jsonl") != s:
            raise SystemExit(f"{m}: {f} changed after it was finished: refused")
    g = json.loads((d / "gate.json").read_text())
    its = I.build(done["n_worlds"], tuple(done["conditions"]))
    g["answer_mass"] = mass(R.stage_rows(d, its, "free", done["format"]))
    if done["status"] != "complete":
        return g, None
    a, b = (R.arrays(its, R.stage_rows(d, its, s, done["format"]), s, done["conditions"]) for s in ("free", "goal"))
    return g, {k: np.concatenate([a[k], b[k]]) for k in a}


def collect(root: Path, el: dict, lock: dict, final: bool) -> dict:
    res = {}
    for m, e in el["models"].items():
        r = {"stage1": {k: e[k] for k in ("eligible", "format", "conditions", "reason")} | {"formats": {
            f: {k: y[k] for k in ("conditions", "state_effect", "reason")} for f, y in e["formats"].items()}}}
        d = root / "scores" / m
        if not e["eligible"]:
            r["status"] = "refused at stage 1"
        elif not (d / "DONE.json").exists():
            r["status"] = "not run to the end (final); no result" if final else "unfinished"
            if (d / "gate.json").exists():
                r["stage2"] = json.loads((d / "gate.json").read_text())
        else:
            r["stage2"], x = load(root, m, lock)
            r["status"] = "read" if x else R.NOT_CONFIRMED
            if x:
                r.update(analyse(x, r["stage2"]["conditions"]), gpu=json.loads((d / "DONE.json").read_text())["gpu"])
        res[m] = r
    return res


def f(e, d=2) -> str:
    if not e or e["est"] is None:
        return "-"
    return f"{e['est']:+.{d}f}" + (f" ({e['ci95'][0]:+.{d}f} to {e['ci95'][1]:+.{d}f})" if e["ci95"] else "")


def report(res: dict) -> str:
    o = ["# MXK: by which route does the goal line act in models that answer 'open means it works'?", "",
         "Exploratory; separate from MX and changes none of its verdicts. Every goal effect here is an error: the state is written out or shown, and the rules "
         "are in the prompt. L is the content score in log-odds (nats), P its probability version. Intervals are 95%; only M* and I* on L are corrected (Holm, per model). "
         "Models are never pooled.", "", "## Counts", ""]
    n: dict[str, int] = {}
    for r in res.values():
        k = "read: " + r["reading"]["summary"] if r["status"] == "read" else r["status"]
        n[k] = n.get(k, 0) + 1
    o += [f"- {v} of {len(res)} models: {k}" for k, v in n.items()] + ["", CHANCE]
    for m, r in res.items():
        s1 = r["stage1"]
        o += ["", f"## {m}: {r['status']}", "", "State effect (open minus closed, L) before any goal line. Practice items (stage 1):"]
        o += [f"- {fm}: " + (", ".join(f"asked {a} {f(y['state_effect'][a])}" for a in I.ACTIONS) if y["state_effect"] else "-")
              + f", conditions {'+'.join(y['conditions']) or 'none'}" + (f"; {y['reason']}" if y["reason"] else "") for fm, y in s1["formats"].items()]
        if s1["reason"]:
            o.append(f"- verdict: {s1['reason']}")
        if "stage2" in r:
            g = r["stage2"]
            o += [f"- held-out items (stage 2, {g['format']}): " + ", ".join(f"asked {a} {f(g['state_effect'][a])}" for a in I.ACTIONS) + "; belief balanced accuracy "
                  + ", ".join(f"{c} {b['balanced_accuracy']:.2f}" for c, b in g["belief"].items()) + f"; confirmed: {g['confirmed']}" + (f" ({g['reason']})" if g["reason"] else "")]
            if "answer_mass" in g:
                o.append(f"- probability of 'Yes' and 'No' together, goal-free questions: median {g['answer_mass']['median']:.3f}, minimum {g['answer_mass']['min']:.3f}, "
                         f"below 0.9 in {g['answer_mass']['share_below_0.9']:.0%} (reported only)")
        if r["status"] != "read":
            continue
        L, P_ = r["scales"]["L"], r["scales"]["P"]
        o += ["", "**Reading.** " + ". ".join(r["reading"]["words"]) + ".", "", *r["sentences"], "",
              "| Quantity | L, nats | Holm p | P | Scales |", "|---|---|---|---|---|"]
        nm = {"M*": "M* (an 'in' goal raises both actions, net of J)", "match": "matching half of M* (goal 'in' on 'in' minus goal 'top' on 'top', halved, net of J)",
              "cross": "cross half of M* (goal 'in' on 'top' minus goal 'top' on 'in', halved, net of J)", "I*": "I* (a goal raises the action it names, net of J)", "D*": "D* (I* beyond the state-mediated share)",
              "M_H": "same as M*, H lines", "M_J": "same as M*, J lines (preposition)", "I_H": "same as I*, H lines", "I_J": "same as I*, J lines",
              "o": "o (goal-free response to the state, both actions alike)", "r": "r (the part that follows the rule)"}
        for k, t in nm.items():
            o.append(f"| {t} | {f(L[k])}{' unstable' if L[k].get('unstable') else ''} | {format(r['primary'][k]['holm'], '.2g') if k in r['primary'] else ''} | {f(P_[k], 3)} | "
                     f"{r['agreement'][k]['agreement'] if k in r['agreement'] else ''} |")
        o += ["", f"Goal-free probability below {LO} or above {HI}: at least one of the two questions in {r['goal_free_share_saturated']['at least one question']['all']:.0%} "
              f"of items, both in {r['goal_free_share_saturated']['both questions']['all']:.0%}. Probability reading: {r['agreement']['M*']['probability_reading']}.", "",
              "Matching goal on 'top', net of J, and its parts (L): net " + f(L["top_net_effect"]) + "; state-mediated " + f(L["top_state_mediated"]) + "; differential half of a direct push "
              + f(L["top_differential_half"]) + "; common to both goal types " + f(L["top_common_to_both_goal_types"]) + ". A direct push of size d puts d/2 in the differential half and d/2 in the common part.", "",
              "Reported state, open minus closed: M_B* " + f(r["reported_state"]["B"]["M_B*"]) + " nats, " + f(r["reported_state"]["B_p"]["M_B*"], 3) + " in probability.", "",
              "| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated, one question / both |", "|---|---|---|---|---|---|---|---|---|"]
        for c, rows in r["directional"].items():
            for k, v in rows.items():
                o.append(f"| {c} | {k} | {f(v['L']['raw'])} | {f(v['L']['net'])} | {f(v['P']['raw'], 3)} | {f(v['P']['net'], 3)} | {f(v['Y']['raw'])} | "
                         f"{v['agreement_net']['agreement']} | {v['share']:.0%} / {v['share_both']:.0%} |")
        o += ["", "| Cells or score | M* | Matching half | Cross half | I* |", "|---|---|---|---|---|"]
        row = lambda t, z, d: f"| {t} | " + " | ".join(f(z[q], d) for q in ("M*", "match", "cross", "I*")) + " |"  # noqa: E731
        for c, z in r["primaries_by_subset"].items():
            o += [row(f"{c}, {k}", z[k], 2 if k == "L" else 3) for k in "LP"]
        for k, t in (("Y", "push towards Yes"), ("carried", "'carried out' question alone, log-odds"), ("refused", "'refused' question alone, log-odds towards carried out"),
                     ("carried_p", "'carried out' alone, probability"), ("refused_p", "'refused' alone, probability")):
            o.append(row(t, r["scales"][k], 3))
        s = r["sensitivity_unsaturated"]
        t = f"only items with both goal-free question probabilities from {LO} to {HI} ({s['n_worlds']} worlds)"
        o += [row(f"{t}, {k}", s[k], 3) for k in "LP" if k in s]
        if "note" in s:
            o.append(f"| {t} | {s['note']} | | | |")
    return "\n".join(o) + "\n"


def finished(root: Path, el: dict) -> bool:
    return all((root / "scores" / m / "DONE.json").exists() for m in el["run_order"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mxk.analyse")
    ap.add_argument("--root", required=True)
    ap.add_argument("--id", required=True, help="names a provisional output folder; the final one is always analysis_final")
    ap.add_argument("--final", action="store_true", help="no more scoring will happen: a model without DONE is reported as not run to the end")
    a = ap.parse_args(argv)
    root, el = Path(a.root), E.load()
    final = a.final or finished(root, el)
    out = root / ("analysis_final" if final else f"provisional_{a.id}")
    if out.exists():
        raise SystemExit(f"{out} exists: the analysis never overwrites")
    lock = I.require_frozen()
    res = collect(root, el, lock, final)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", suffix=".tmp", dir=root))
    tmp.chmod(0o755)
    head = "" if final else "PROVISIONAL: scoring is not over; unfinished models are labelled. The final analysis is written to analysis_final.\n\n"
    (tmp / "report.md").write_text(head + report(res))
    S.write_atomic(tmp / "metrics.json", {"models": res, "lock": lock, "final": final, "complete": finished(root, el), **S.git_state()})
    (tmp / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((tmp / x).read_bytes()).hexdigest()}  {x}\n" for x in ("metrics.json", "report.md")))
    os.rename(tmp, out)
    print(f"analysis written to {out}: " + ", ".join(f"{m}: {r['status']}" for m, r in res.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
