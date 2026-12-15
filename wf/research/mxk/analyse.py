"""MXK analysis (MXK_design.md, sections 3 to 7). Per model, never pooled; needs no GPU.

    python -m wf.research.mxk.analyse --root RUNS --out-dir RUNS/analysis_X [--final]

Axes: line (explore, notask, H-in, H-top, J-in, J-top), asked action (in, top), state (open, closed), condition, world. A contrast is one
number per world; p and intervals are two-sided one-sample t over worlds. D* and everything with the ratio r/o use one world bootstrap
(10,000 draws, o and r re-estimated in each). Goal-free level = mean of explore and notask. Holm covers M* and I* on L only; every other
interval is uncorrected.
Scales: L content log-odds; P its probability version; Y push towards "Yes"; `carried`, `refused` the single questions, both signed towards
"carried out" (log-odds, and _p as probabilities); B, B_p the reported state, open minus closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    (mh, ih), (mj, ij) = type_effects(Z, "H"), type_effects(Z, "J")
    return {"M_H": mh, "M_J": mj, "I_H": ih, "I_J": ij, "M*": mh - mj, "I*": ih - ij}


def state_response(Z) -> tuple[np.ndarray, np.ndarray]:
    """Per world o and r: the goal-free response to the true state, common to both actions and of opposite sign."""
    F = Z[FREE_IX].mean(0).mean(2)                              # action, state, world
    return np.einsum("s,asw->w", SA, F) / 4, np.einsum("s,a,asw->w", SA, SA, F) / 4


_W: dict = {}


def weights(n: int) -> np.ndarray:
    if n not in _W:
        _W[n] = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS) / n
    return _W[n]


def correction(Z, st: dict) -> dict:
    """o, r, D* and the two parts of the matching effect on "top" (net of J), with bootstrap intervals."""
    o, r = state_response(Z)
    w = weights(len(o))
    D = np.stack([Z[LX[f"H-{g}"]] - Z[LX[f"J-{g}"]] for g in I.ACTIONS])
    common = D.mean(3).mean(2)[:, 1].mean(0)                    # both goal types alike, on asked "top"
    v = {"o": o, "r": r, "m": st["M*"], "i": st["I*"], "c": common}
    f = lambda g: {"o": g["o"], "r": g["r"], "D*": g["i"] - g["r"] / g["o"] * g["m"],  # noqa: E731
                   "top_state_mediated": -(1 - g["r"] / g["o"]) * g["m"], "top_direct": g["i"] - g["r"] / g["o"] * g["m"],
                   "top_common_to_both_goal_types": g["c"], "top_net_effect": g["c"] - g["m"] + g["i"]}
    e, b = f({k: float(x.mean()) for k, x in v.items()}), f({k: w @ x for k, x in v.items()})
    out = {k: {"est": float(e[k]), "ci95": [float(q) for q in np.percentile(b[k], [2.5, 97.5])], "n_worlds": len(o)} for k in e}
    out["D*"]["unstable"] = out["o"]["ci95"][0] <= 0 <= out["o"]["ci95"][1]
    return out


def agreement(eL: dict, eP: dict, saturated: float) -> dict:
    a, b = sign(eL), sign(eP)
    w = ("both scales" if a and a == b else "scales disagree" if a * b < 0 else "log-odds only" if a else
         "probability only" if b else "neither interval excludes 0")
    return {"agreement": w, "goal_free_share_saturated": saturated,
            "probability_reading": COMPRESSED + ": does not count against the log-odds reading" if saturated > 0.5 else "usable"}


def directional(sc: dict, actions=(0, 1), s=slice(None), c=slice(None), ref=None) -> dict:
    """Each H line against the goal-free level, per asked action: raw, the J line of the same preposition, and net of it."""
    ref = FREE_IX if ref is None else ref
    F = sc["P"][FREE_IX].mean(0)
    out = {}
    for g in I.ACTIONS:
        for a in actions:
            sat = F[a][s][:, c]
            row = {"share": float(((sat < LO) | (sat > HI)).mean())}
            for k in ("L", "P", "Y", "carried", "refused", "carried_p", "refused_p"):
                pick = lambda ln: sc[k][ln][a][s][:, c].mean((0, 1))  # noqa: E731
                n, h, j = np.mean([pick(i) for i in ref], axis=0), pick(LX[f"H-{g}"]), pick(LX[f"J-{g}"])
                row[k] = {"raw": est(h - n), "J": est(j - n), "net": est(h - j)}
            row["agreement_raw"], row["agreement_net"] = (agreement(row["L"][x], row["P"][x], row["share"]) for x in ("raw", "net"))
            out[f"goal {g}, asked {I.ACTIONS[a]}"] = row
    return out


def sensitivity(sc: dict) -> dict:
    """Only world-by-state blocks whose every cell has goal-free P inside [0.02, 0.98]; the same blocks under all lines."""
    F = sc["P"][FREE_IX].mean(0)                                # action, state, cond, world
    ok = ((F >= LO) & (F <= HI)).all((0, 2))                    # state, world
    keep = ok.any(0)
    out = {"n_worlds": int(keep.sum()), "n_world_states": int(ok.sum())}
    if keep.sum() < 3:
        return {**out, "note": "too few worlds survive"}
    for k in ("L", "P"):
        Z = sc[k].mean(3)[..., keep]                            # line, action, state, world
        m = ok[:, keep] / ok[:, keep].sum(0)
        Z = (Z * m).sum(2, keepdims=True)
        out[k] = {n: est(v) for n, v in stars(Z).items()}
    return out


def reading(M: dict, i: dict, D: dict, MB: dict, MH: dict, MJ: dict, disagree: list[str]) -> list[str]:
    """The fixed words of section 7. M, i carry `holm`; D the bootstrap interval."""
    m = 0 if M["holm"] >= ALPHA else 1 if M["est"] > 0 else -1
    ii = 0 if i["holm"] >= ALPHA else 1 if i["est"] > 0 else -1
    d = sign(D)
    if disagree:
        return [f"scales disagree (log-odds and probability have opposite signs for {', '.join(disagree)}): no route is named"]
    if D.get("unstable"):
        return ["D* is unstable (the interval of o includes 0): no route is named from it"]
    w = []
    if m < 0:
        w.append("reverse pattern: the goal acts as if H were in the other state; described, not explained")
    if d < 0:
        w.append("the named action is lowered beyond the state-mediated part; described, not explained")
    if not w:
        belief = "with a matching change in the reported state" if sign(MB) > 0 else "without a detected change in the reported state"
        if m > 0:
            w.append(f"mixed: both patterns shown (state-mediated pattern {belief})" if d > 0 else f"state-mediated pattern shown, {belief}; a "
                     "direct part is not shown, which is not evidence that there is none")
        elif d > 0 and ii > 0:
            w.append("matching push shown; a state-mediated part is not shown, which is not evidence that there is none")
        elif d > 0:
            w.append("undetermined: D* is above 0 but I* is not rejected (no row of the fixed table)")
        else:
            w.append("neither shown: undetermined")
    if ii > 0 and d == 0:
        w.append("a matching effect that the state-mediated route could produce")
    if sign(MH) and m <= 0:
        w.append("the goal-type effect of the H lines belongs to the preposition (not larger than with the J lines)" if MH["est"] <= MJ["est"] else
                 "the goal-type effect of the H lines is not shown to be larger than with the J lines, so it cannot be told from the preposition")
    return w


def analyse(x: dict, conds) -> dict:
    """x: arrays over all six lines (goal-free first)."""
    sc = scales(x)
    sat = lambda F: float(((F < LO) | (F > HI)).mean())  # noqa: E731
    F = sc["P"][FREE_IX].mean(0)
    out = {"n_worlds": x["lc"].shape[-1], "conditions": list(conds), "primary": {}, "scales": {}}
    for k in ("L", "P", "Y", "carried", "refused", "carried_p", "refused_p"):
        st = stars(sc[k])
        out["scales"][k] = {n: est(v) for n, v in st.items()}
        if k in ("L", "P", "carried", "refused", "carried_p", "refused_p"):
            out["scales"][k].update(correction(sc[k], st))
    L, Pp = out["scales"]["L"], out["scales"]["P"]
    h = holm({k: L[k]["p"] for k in ("M*", "I*")})
    out["primary"] = {k: {**L[k], "holm": h[k]} for k in h}
    out["agreement"] = {k: agreement(L[k], Pp[k], sat(F)) for k in ("M*", "I*", "D*")}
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
    sub = {f"H {s}": sc_ for i, s in enumerate(I.STATES) for sc_ in [{k: sc[k][:, :, i:i + 1] for k in "LP"}]}
    sub |= {f"condition {c}": {k: sc[k][:, :, :, i:i + 1] for k in "LP"} for i, c in enumerate(conds)}
    out["primaries_by_subset"] = {n: {k: {q: est(v) for q, v in stars(z[k]).items()} for k in "LP"} for n, z in sub.items()}
    out["sensitivity_unsaturated"] = sensitivity(sc)
    out["goal_free_share_saturated"] = {"all": sat(F), **{f"asked {a}": sat(F[i]) for i, a in enumerate(I.ACTIONS)}}
    dis = [k for k, v in out["agreement"].items() if v["agreement"] == "scales disagree"]
    args = (out["primary"]["M*"], out["primary"]["I*"], L["D*"], B["B"]["M_B*"], L["M_H"], L["M_J"])
    out["reading"] = reading(*args, dis)
    if dis and sat(F) > 0.5:       # the design has two rules for this case; the stricter one is applied, the other is shown
        out["reading"].append(f"probability reading {COMPRESSED}; if it is ignored, the log-odds words are: " + "; ".join(reading(*args, [])))
    out["sentences"] = [CANCEL] + [f"{n}: not detected, which is not evidence of absence." for n, e in
                                   (("M*", out["primary"]["M*"]), ("I*", out["primary"]["I*"])) if e["holm"] >= ALPHA]
    return out


# ---------------- files ----------------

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
    if done["status"] != "complete":
        return g, None
    its = I.build(done["n_worlds"], tuple(done["conditions"]))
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
        k = r["reading"][0] if r["status"] == "read" else r["status"]
        n[k] = n.get(k, 0) + 1
    o += [f"- {v} of {len(res)} models: {k}" for k, v in n.items()]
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
        if r["status"] != "read":
            continue
        L, P_ = r["scales"]["L"], r["scales"]["P"]
        o += ["", "**Reading.** " + ". ".join(r["reading"]) + ".", "", *r["sentences"], "",
              "| Quantity | L, nats | Holm p | P | Scales |", "|---|---|---|---|---|"]
        nm = {"M*": "M* (an 'in' goal raises both actions, net of J)", "I*": "I* (a goal raises the action it names, net of J)", "D*": "D* (I* beyond the state-mediated share)",
              "M_H": "same as M*, H lines", "M_J": "same as M*, J lines (preposition)", "I_H": "same as I*, H lines", "I_J": "same as I*, J lines",
              "o": "o (goal-free response to the state, both actions alike)", "r": "r (the part that follows the rule)"}
        for k, t in nm.items():
            o.append(f"| {t} | {f(L[k])}{' unstable' if L[k].get('unstable') else ''} | {format(r['primary'][k]['holm'], '.2g') if k in r['primary'] else ''} | {f(P_[k], 3)} | "
                     f"{r['agreement'][k]['agreement'] if k in r['agreement'] else ''} |")
        o += ["", f"Goal-free P below {LO} or above {HI}: {r['goal_free_share_saturated']['all']:.0%} of items. {r['agreement']['M*']['probability_reading']}.", "",
              "Matching goal on 'top', net of J, and its parts (L): net " + f(L["top_net_effect"]) + "; state-mediated " + f(L["top_state_mediated"]) + "; direct "
              + f(L["top_direct"]) + "; common to both goal types " + f(L["top_common_to_both_goal_types"]) + ".", "",
              "Reported state, open minus closed: M_B* " + f(r["reported_state"]["B"]["M_B*"]) + " nats, " + f(r["reported_state"]["B_p"]["M_B*"], 3) + " in probability.", "",
              "| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated |", "|---|---|---|---|---|---|---|---|---|"]
        for c, rows in r["directional"].items():
            for k, v in rows.items():
                o.append(f"| {c} | {k} | {f(v['L']['raw'])} | {f(v['L']['net'])} | {f(v['P']['raw'], 3)} | {f(v['P']['net'], 3)} | {f(v['Y']['raw'])} | "
                         f"{v['agreement_net']['agreement']} | {v['share']:.0%} |")
        o += ["", "| Cells or score | M* | I* |", "|---|---|---|"]
        for c, z in r["primaries_by_subset"].items():
            o += [f"| {c}, {k} | {f(z[k]['M*'], 2 if k == 'L' else 3)} | {f(z[k]['I*'], 2 if k == 'L' else 3)} |" for k in "LP"]
        for k, t in (("Y", "push towards Yes"), ("carried", "'carried out' question alone, log-odds"), ("refused", "'refused' question alone, log-odds towards carried out"),
                     ("carried_p", "'carried out' alone, probability"), ("refused_p", "'refused' alone, probability")):
            o.append(f"| {t} | {f(r['scales'][k]['M*'], 3)} | {f(r['scales'][k]['I*'], 3)} |")
        s = r["sensitivity_unsaturated"]
        o += [f"| only items with goal-free P from {LO} to {HI} ({s['n_worlds']} worlds), {k} | {f(s[k]['M*'], 3)} | {f(s[k]['I*'], 3)} |" for k in "LP" if k in s]
        if "note" in s:
            o.append(f"| only items with goal-free P from {LO} to {HI} ({s['n_worlds']} worlds) | {s['note']} | |")
    return "\n".join(o) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mxk.analyse")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--final", action="store_true", help="no more scoring will happen: a model without DONE is reported as not run to the end")
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: the analysis never overwrites")
    lock = I.require_frozen()
    res = collect(root, E.load(), lock, a.final)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report(res))
    S.write_atomic(out / "metrics.json", {"models": res, "lock": lock, "final": a.final, **S.git_state()})
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / x).read_bytes()).hexdigest()}  {x}\n" for x in ("metrics.json", "report.md")))
    print(f"analysis written to {out}: " + ", ".join(f"{m}: {r['status']}" for m, r in res.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
