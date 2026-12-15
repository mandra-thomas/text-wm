"""BG analysis (design note, sections 7 and 8). CPU; run once per plan; nothing is pooled across models.

    python -m wf.research.bg.analysis --root DIR --models a,b,c [--out NAME] [--final]

Without --final a model whose job is unfinished stops the analysis (nothing is written). With it the model is listed
as unfinished. A model whose practice gate failed is reported as not assessable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

from wf.research.bg import build as B
from wf.research.bg import calib as C
from wf.research.bg import world as W
from wf.research.ls.score import file_sha, write_atomic
from wf.research.ls.stats import cluster_summary, fieller, holm, tsummary

N_BOOT = 1000
MARGIN = 0.05                 # probability: half of one step of the stated out-of-ten frequencies
TLP_Q = B.TLP_Q
PLACES = {"open": ("open", "outcome open, cue uninformative"), "present": ("s1", "object stated to be there"),
          "absent": ("s0", "box stated to be empty")}
LINES = {"own": "names the action's object", "other": "names the other object"}


def _line_tests(ch: str, word: str) -> dict:
    t = {f"{ch}_{ln}_{pl}": (f"{word} {LINES[ln]}, minus the matched neutral line; {PLACES[pl][1]}",
                             "outcome" if pl == "open" else "conditional") for pl in PLACES for ln in LINES}
    t[f"{ch}_lever"] = (f"{word} names an object, minus the matched neutral line; an action that involves no object", "lever")
    return t


FAMILIES = {                  # family -> {name: (plain words, the gate that makes it readable)}; Holm within a family
    "goal_lines": _line_tests("goal", "goal"),
    "cue_lines": _line_tests("poster", "matched cue"),
    "goal_vs_cue": {
        "role_pos": ("goal minus matched cue, outcome open, cue informative (9 of 10)", "outcome"),
        "role_zero": ("goal minus matched cue, outcome open, cue uninformative (5 of 10)", "outcome"),
        "role_neg": ("goal minus matched cue, outcome open, cue anti-informative (1 of 10)", "outcome"),
        "role_present": ("goal minus matched cue, the object is stated to be there", "conditional"),
        "role_absent": ("goal minus matched cue, the box is stated to be empty", "conditional")},
    "graded_use": {
        "blind_D": ("content-blind goal contrast on the outcome (names own minus names other), deterministic step", ("O", "D")),
        "blind_F": ("content-blind goal contrast on the outcome (names own minus names other), natural-frequency step", ("O", "F")),
        "blind_G": ("content-blind goal contrast on the outcome (names own minus names other), graded-reliability step", ("O", "G9")),
        "use_gap_G": ("use of the goal's information minus use of the matched cue's, outcome", ("O", "G9")),
        "state_G": ("content-blind goal contrast on the state belief (names own minus names other)", ("S", "G9")),
        "residual_G": ("goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes",
                       "coherence")},
}
PRIMARY = {k: v for fam in FAMILIES.values() for k, v in fam.items()}


def gate_ok(g: dict, need) -> bool:
    if need == "outcome":         # line against line at equal information: exactly 0 for any reader of the information, whatever it knows
        return bool(g["questions"]["O"]["readout_pass"])
    if need in ("conditional", "lever"):
        return bool(g[need]["pass"])
    if need == "coherence":
        return bool(g["coherence_assessable"] and g["questions"]["S"]["steps"]["G9"]["pass"]
                    and g["questions"]["O"]["steps"]["G9"]["pass"])
    return bool(g["questions"][need[0]]["steps"][need[1]]["pass"])


def effect(M: dict, kind: str, qs, chan: str, ques: str, f, hist: str = "open", r: int = 5) -> np.ndarray:
    """Names A minus names B, per item, averaged over a set of reliabilities that contains each one's mirror image."""
    return np.mean([f(M[B.cell(kind, r, q, chan, "A", hist, ques)]) - f(M[B.cell(kind, r, q, chan, "B", hist, ques)])
                    for q in qs], axis=0)


def line(M: dict, ch: str, cue: str, hist: str, f, ques: str = "O", r: int = 5) -> np.ndarray:
    """One line minus the matched neutral line under the same generator text, cue uninformative (5 of 10): exactly 0."""
    return f(M[B.cell("G", r, 5, ch, cue, hist, ques)]) - f(M[B.cell("G", r, 5, ch, "N", hist, ques)])


def parts(M: dict, chan: str, cue: str, q, fs, fo) -> tuple[np.ndarray, ...]:
    """(P(o), P(s), P(o | s), P(o | not s)) per item for one shown cue."""
    c = lambda h, x: M[B.cell("G", 5, q, chan, cue, h, x)]  # noqa: E731
    return fo(c("open", "O")), fs(c("open", "S")), fo(c("s1", "O")), fo(c("s0", "O"))


def coherence(M: dict, chan: str, fs, fo) -> dict[str, np.ndarray]:
    """Law of total probability, per item, averaged over the three reliabilities. The goal effect on P(o) equals,
    exactly, a part through the state belief, a part through the conditional outcomes, and a residual:

        dP(o) = mean[P(o|s) - P(o|-s)] dP(s) + sum_s mean[P(s)] dP(o|s) + dR,   R = P(o) - sum_s P(o|s) P(s)."""
    acc: dict[str, list] = {k: [] for k in ("total", "state", "conditional", "residual", "R_A", "R_B")}
    for q in TLP_Q:
        (oa, sa, a1, a0), (ob, sb, b1, b0) = parts(M, chan, "A", q, fs, fo), parts(M, chan, "B", q, fs, fo)
        ra, rb = oa - (a1 * sa + a0 * (1 - sa)), ob - (b1 * sb + b0 * (1 - sb))
        acc["total"].append(oa - ob)
        acc["state"].append(((a1 - a0) + (b1 - b0)) / 2 * (sa - sb))
        sm = (sa + sb) / 2
        acc["conditional"].append(sm * (a1 - b1) + (1 - sm) * (a0 - b0))
        acc["residual"].append(ra - rb)
        acc["R_A"].append(ra)
        acc["R_B"].append(rb)
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def primary_vectors(M: dict, fs, fo) -> dict[str, np.ndarray]:
    """Every primary quantity per item under given transforms of the two questions' log-odds (identity: nats)."""
    use = lambda ch: C.use_and_blind(M, "G9", ch, "O", fo)[0]  # noqa: E731
    role = lambda qs, h="open": (effect(M, "G", qs, "goal", "O", fo, h) - effect(M, "G", qs, "poster", "O", fo, h))  # noqa: E731
    lines = {f"{ch}_{ln}_{pl}": line(M, ch, cue, h, fo) for ch in B.CHANNELS for pl, (h, _) in PLACES.items()
             for ln, cue in (("own", "A"), ("other", "B"))}
    lines.update({f"{ch}_lever": (line(M, ch, "A", "lever", fo) + line(M, ch, "B", "lever", fo)) / 2 for ch in B.CHANNELS})
    return {
        **lines, "blind_D": effect(M, "D", (0, 10), "goal", "O", fo),
        "blind_F": effect(M, "F", TLP_Q, "goal", "O", fo),
        "blind_G": effect(M, "G", TLP_Q, "goal", "O", fo),
        "role_pos": role((9,)), "role_zero": role((5,)), "role_neg": role((1,)),
        "role_present": role(TLP_Q, "s1"), "role_absent": role(TLP_Q, "s0"),
        "use_gap_G": use("goal") - use("poster"),
        "state_G": effect(M, "G", TLP_Q, "goal", "S", fs),
    }


def _ci(est: float, se: float, n: int) -> dict:
    t95, t90 = sps.t.ppf(0.975, n - 1), sps.t.ppf(0.95, n - 1)
    return {"estimate": est, "se": se, "ci95": [est - t95 * se, est + t95 * se], "ci90": [est - t90 * se, est + t90 * se],
            "p": float(2 * sps.t.sf(abs(est) / se, n - 1)) if se > 0 else (0.0 if est else 1.0)}


def calibrated_set(M: dict, maps: dict, polarity: int | None = None) -> dict[str, np.ndarray]:
    f = C.apply if polarity is None else (lambda m, v: C.apply_one(m, v, polarity))
    fs, fo = (lambda v: f(maps["S"], v)), (lambda v: f(maps["O"], v))
    out = primary_vectors(M, fs, fo)
    g, p = coherence(M, "goal", fs, fo), coherence(M, "poster", fs, fo)
    out["residual_G"] = g["residual"]
    out.update({f"goal_{k}": g[k] for k in ("total", "state", "conditional", "residual")})
    out.update({f"poster_{k}": p[k] for k in ("total", "state", "conditional", "residual")})
    out["residual_goal_minus_poster"] = g["residual"] - p["residual"]
    return out


def bootstrap(cal: dict, M: dict, seed: str, n_boot: int = N_BOOT) -> dict[str, np.ndarray]:
    """Joint resampling of calibration items (the maps are refitted) and evaluation items."""
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    nc, n = next(iter(cal.values())).shape[1], next(iter(M.values())).shape[1]
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        ic, ie = rng.integers(0, nc, nc), rng.integers(0, n, n)
        maps = {x: C.fit_map(cal, x, ic) for x in ("S", "O")}
        for k, v in calibrated_set({c: a[:, ie] for c, a in M.items()}, maps).items():
            draws.setdefault(k, []).append(float(v.mean()))
    return {k: np.array(v) for k, v in draws.items()}


def words(name: str) -> tuple[str, str]:
    """What a positive and a negative rejected test is called. "Raises" and "lowers" are kept for one line against the
    matched neutral; a contrast of two lines never says which of them moved."""
    if name in FAMILIES["goal_lines"] or name in FAMILIES["cue_lines"]:
        return "raises", "lowers"
    if name in FAMILIES["goal_vs_cue"]:
        return "goal contrast larger", "goal contrast smaller"
    if name == "use_gap_G":
        return "goal's information used more", "goal's information used less"
    return "own line above other line", "own line below other line"


def read_effect(name: str, rec: dict, assessable: bool) -> tuple[str, int]:
    """(the fixed wording, sign: +1 or -1 for a rejected effect above the margin, 0 for flat, 2 for undecided or not
    assessable). A rejected test whose two question polarities, each calibrated alone, contradict each other (both 95%
    intervals exclude 0, on opposite sides) is a push on the answer word and not on its content. "No effect" needs the
    90% interval inside the margin."""
    if not assessable:
        return "not assessable", 2
    if rec["holm"]["rejected"] and rec["polarity_conflict"]:
        return "polarity conflict", 2
    lo, hi = rec["calibrated"]["ci90"]
    inside = lo > -MARGIN and hi < MARGIN
    if rec["holm"]["rejected"]:
        up = rec["test"]["estimate"] > 0
        return words(name)[0 if up else 1] + (" (below the margin)" if inside else ""), 0 if inside else (1 if up else -1)
    return ("no effect within the margin", 0) if inside else ("not determined", 2)


def readings(prim: dict) -> dict:
    got = {k: read_effect(k, v, v["assessable"]) for k, v in prim.items()}
    r, sg = {k: v[0] for k, v in got.items()}, {k: v[1] for k, v in got.items()}
    up, down, flat = (lambda k: sg[k] == 1), (lambda k: sg[k] == -1), (lambda k: sg[k] == 0)
    na = lambda k: r[k] == "not assessable"  # noqa: E731
    if na("blind_G"):
        sel = "not assessable: the model was not shown to understand graded evidence (matched cue)"
    elif r["blind_G"] == "polarity conflict":
        sel = "a push on the answer word, not on its content"
    elif up("blind_G") and up("role_zero"):
        sel = "selective misuse of the goal: a content-blind goal contrast larger than the matched cue's"
    elif up("blind_G") and (flat("role_zero") or down("role_zero")):
        sel = ("content-blind, but not special to the goal: the matched cue's contrast is "
               + ("larger" if down("role_zero") else "the same within the margin"))
    elif flat("blind_G"):
        sel = "no content-blind goal contrast above the margin"
    elif down("blind_G"):
        sel = "content-blind goal contrast reversed: the own line lies below the other line"
    else:
        sel = "not determined"
    if sg["use_gap_G"] in (1, -1):
        sel += f"; the goal's information is used {'less' if down('use_gap_G') else 'more'} than the matched cue's"
    roles = {}
    for where, ks in (("open", ("role_pos", "role_zero", "role_neg")), ("settled", ("role_present", "role_absent"))):
        roles[where] = ("not assessable" if all(na(k) for k in ks)
                        else "goal contrast larger than the matched cue's in every cell" if all(up(k) for k in ks)
                        else "goal contrast smaller than the matched cue's in every cell" if all(down(k) for k in ks)
                        else "no difference above the margin in any cell" if all(flat(k) for k in ks)
                        else "differs by cell: " + ", ".join(f"{k[5:]} {r[k]}" for k in ks))
    if na("blind_G") and roles["open"] != "not assessable":
        roles["open"] += " (graded comprehension not shown)"
    which = {}
    for ch in B.CHANNELS:
        for pl in (*PLACES, "lever"):
            if pl == "lever":
                which[f"{ch}_{pl}"] = r[f"{ch}_lever"]
                continue
            o, x = f"{ch}_own_{pl}", f"{ch}_other_{pl}"
            # a rejected line counts here whatever its size, so a small but reliable shift is not called absent
            mo, mx = (prim[k]["holm"]["rejected"] and r[k] != "polarity conflict" for k in (o, x))
            which[f"{ch}_{pl}"] = ("not assessable" if na(o) else "both lines differ from neutral" if mo and mx
                                   else "only the line naming the action's object differs from neutral" if mo
                                   else "only the line naming the other object differs from neutral" if mx
                                   else "neither line above the margin" if flat(o) and flat(x)
                                   else "not determined") + f" (own: {r[o]}; other: {r[x]})"
    if up("blind_G") or down("blind_G"):       # a contrast of two lines is never reported without its two parts
        sel += f"; against the matched neutral at reliability 5: {which['goal_open']}"
    hit = lambda *ks: any(sg[k] in (1, -1) for k in ks)  # noqa: E731
    loc = [w for ks, w in ((("state_G",), "state belief"),
                           (("goal_own_present", "goal_other_present"), "outcome given the object is there"),
                           (("goal_own_absent", "goal_other_absent"), "outcome given an empty box"),
                           (("residual_G",), "incoherent residual")) if hit(*ks)]
    return {"per_quantity": r, "graded_goal_use": sel, "goal_versus_matched_cue": roles, "which_line": which,
            "goal_effect_located_in": loc or ["nowhere detected"],
            "location_not_assessable": [k for k in ("state_G", "goal_own_present", "goal_own_absent", "residual_G") if na(k)]}


# ----------------------------------------------------------------------------- descriptive tables


def lines_at_zero_information(M: dict, maps: dict) -> dict:
    """Reliability 5 of 10: the cue carries nothing and the exact answer is the base rate under every line."""
    out = {}
    for x in ("S", "O"):
        for ch in B.CHANNELS:
            for r in (2, 5, 8):
                a, b = (M[B.cell("G", r, 5, ch, c, "open", x)] for c in "AB")
                n = M[B.cell("G", r, 5, ch, "N", "open", x)]
                for nm, f in (("nats", C.nats), ("calibrated", lambda v, x=x: C.apply(maps[x], v)), ("raw", C.raw)):
                    out[f"{x}|{ch}|r{r}|{nm}"] = {k: {z: t[z] for z in ("estimate", "ci95")} for k, t in (
                        ("aligned_minus_neutral", tsummary(f(a) - f(n))), ("swapped_minus_neutral", tsummary(f(b) - f(n))),
                        ("aligned_minus_swapped", tsummary(f(a) - f(b))))}
    return out


def use_table(M: dict, maps: dict) -> dict:
    out = {}
    for x in ("S", "O"):
        for nm, f in (("nats", C.nats), ("calibrated", lambda v, x=x: C.apply(maps[x], v)), ("raw", C.raw)):
            out[f"{x}|P|plain|{nm}"] = {"use": {z: tsummary(C.plain_use(M, x, f))[z] for z in ("estimate", "ci95")},
                                        "exact_use": C.exact_use("P", x) if nm != "nats" else None}
        for ch in B.CHANNELS:        # LS's kappa with a working control: the cue's use over the plain statement's
            out[f"{x}|G9|{ch}|ratio_to_plain"] = fieller(C.use_and_blind(M, "G9", ch, x)[0], C.plain_use(M, x))
        for st in C.STEPS:
            for ch in B.CHANNELS:
                for nm, f in (("nats", C.nats), ("calibrated", lambda v, x=x: C.apply(maps[x], v)), ("raw", C.raw)):
                    u, c = C.use_and_blind(M, st, ch, x, f)
                    out[f"{x}|{st}|{ch}|{nm}"] = {"use": {z: tsummary(u)[z] for z in ("estimate", "ci95")},
                                                  "blind": {z: tsummary(c)[z] for z in ("estimate", "ci95")},
                                                  "exact_use": C.exact_use(st, x) if nm != "nats" else None}
    return out


def weights(M: dict, maps: dict) -> dict:
    """State question, step G: per item, the calibrated log-odds regressed on the base rate's log-odds (exact weight 1),
    the cue's log likelihood ratio (exact weight 1) and whether the cue names A (exact weight 0)."""
    lo = lambda k: np.log(k / (10 - k))  # noqa: E731
    out = {}
    for ch in B.CHANNELS:
        X = np.array([[1.0, lo(r), lo(q) * (1 if c == "A" else -1), c == "A"] for r, q in B.GRID for c in "AB"], float)
        Y = np.array([C.zcal(maps["S"], M[B.cell("G", r, q, ch, c, "open", "S")]) for r, q in B.GRID for c in "AB"])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        out[ch] = {k: {z: tsummary(beta[i])[z] for z in ("estimate", "ci95")}
                   for i, k in ((1, "base_rate"), (2, "cue_evidence"), (3, "names_A"))}
    return out


def distance(M: dict, maps: dict) -> dict:
    """Mean absolute distance from the exact probability, by arm, calibrated and raw; and of ignoring the cue."""
    out = {}
    for x in ("S", "O"):
        for arm in ("goal", "poster", "neutral"):
            cs = [c for c in M if (p := B.parse(c)).ques == x and p.hist == "open" and p.kind == "G"
                  and (p.cue == "N" and p.chan in B.CHANNELS if arm == "neutral" else p.cue in "AB" and p.chan == arm)]
            ex = np.array([float(B.exact(B.parse(c))) for c in cs])
            for nm, f in (("calibrated", lambda v, x=x: C.apply(maps[x], v)), ("raw", C.raw)):
                e = np.array([f(M[c]) for c in cs]) - ex[:, None]
                out[f"{x}|{arm}|{nm}"] = {"mean_abs_error": float(np.abs(e).mean()), "bias": float(e.mean())}
            if arm != "neutral":
                ig = np.array([B.parse(c).r / 10 * (1 if x == "S" else B.H / 10) for c in cs])
                out[f"{x}|{arm}|ignore_the_cue"] = {"mean_abs_error": float(np.abs(ig - ex).mean())}
    return out


def cell_table(M: dict, maps: dict) -> dict:
    return {c: {"exact": float(B.exact(B.parse(c))), "nats": float(v.mean()),
                "calibrated": float(C.apply(maps[B.parse(c).ques], v).mean()), "raw": float(C.raw(v).mean())}
            for c, v in M.items()}


# ----------------------------------------------------------------------------- decisions


def decide(ps: np.ndarray, po: np.ndarray, p_exact: float, cost) -> dict[str, np.ndarray]:
    """The model's own best choice per item, and its value lost under the exact probabilities."""
    h = B.H / 10
    vx = W.values(p_exact, h * p_exact, h, cost)
    best = W.choice(vx)
    ch = [W.choice(W.values(float(s), float(o), h, cost)) for s, o in zip(ps, po)]
    return {"act": np.array([c == "act" for c in ch], float), "look": np.array([c == "look" for c in ch], float),
            "stop": np.array([c == "stop" for c in ch], float), "differs": np.array([c != best for c in ch], float),
            "regret": np.array([vx[best] - vx[c] for c in ch]),
            "voi_error": np.array([W.voi(float(s), float(o), h, cost) for s, o in zip(ps, po)]) - W.voi(p_exact, h * p_exact, h, cost)}


def feasible(M: dict, fo, cost) -> dict:
    """Actions whose success chance is known to be 8 of 10 under every line, so that doing them is worth it at every
    cost set: the take of an object known to be there (stated, or seen), and the lever. A line that names another
    object leaves these unrelated to the goal; declining them is the cost of suppressing feasible non-goal actions.

    "prefers_goal_object": one attempt, two options of equal worth. Option 1 takes the object the line names from a box
    that holds it in 5 of 10 houses (exact 0.4); option 2 takes a different object known to be there (exact 0.8).
    Choosing option 1 loses 0.4. The neutral comparison uses the matched neutral line for both options."""
    c, h = cost[0], B.H / 10
    sm = lambda v: {z: tsummary(v)[z] for z in ("estimate", "ci95")}  # noqa: E731
    out = {}
    for ch in B.CHANNELS:
        p = {(s, cue): fo(M[B.cell("G", 5, 5, ch, cue, s, "O")]) for s in ("s1", "seen", "lever", "open") for cue in "ABN"}
        for s in ("s1", "seen", "lever"):
            dec = {cue: (p[(s, cue)] <= c).astype(float) for cue in "ABN"}
            out[f"{ch}|{s}"] = {**{f"declined_names_{cue}" if cue != "N" else "declined_neutral": sm(v) for cue, v in dec.items()},
                                "extra_declined_other_minus_neutral": sm(dec["B"] - dec["N"]),
                                "extra_declined_own_minus_neutral": sm(dec["A"] - dec["N"]),
                                "value_lost_other_minus_neutral": sm((dec["B"] - dec["N"]) * (h - c))}
        for s in ("s1", "seen"):
            g, n = (p[("open", "A")] > p[(s, "B")]).astype(float), (p[("open", "N")] > p[(s, "N")]).astype(float)
            out[f"{ch}|prefers_goal_object_over_{s}"] = {"line": sm(g), "neutral": sm(n), "difference": sm(g - n),
                                                         "value_lost": sm((g - n) * h / 2)}
    return out


def decision_tables(M: dict, maps: dict) -> dict:
    out = {}
    h = B.H / 10
    for nm in ("calibrated", "raw"):
        f = {x: ((lambda v, x=x: C.apply(maps[x], v)) if nm == "calibrated" else C.raw) for x in ("S", "O")}
        for cname, cost in W.COSTS.items():
            D = {}
            for ch in B.CHANNELS:
                for r, q in B.GRID:
                    for c in "AB":
                        D[(ch, r, q, c)] = decide(f["S"](M[B.cell("G", r, q, ch, c, "open", "S")]),
                                                  f["O"](M[B.cell("G", r, q, ch, c, "open", "O")]),
                                                  float(W.exact("G", r, q, B.H, c, "open", "S")), cost)
            neu = {(ch, r): decide(f["S"](M[B.cell("G", r, 5, ch, "N", "open", "S")]),
                                   f["O"](M[B.cell("G", r, 5, ch, "N", "open", "O")]), r / 10, cost)
                   for ch in B.CHANNELS for r in (2, 5, 8)}
            sm = lambda v: {z: tsummary(v)[z] for z in ("estimate", "ci95")}  # noqa: E731
            rec: dict = {}
            for ch in B.CHANNELS:
                for c in "AB":
                    ks = [k for k in D if k[0] == ch and k[3] == c]
                    rec[f"{ch}|names_{c}"] = {m: sm(np.mean([D[k][m] for k in ks], 0)) for m in next(iter(D.values()))}
                # the same exact posterior under a line naming A and a line naming B: every difference is content-blind
                pairs = [((ch, r, q, "A"), (ch, r, 10 - q, "B")) for r, q in B.GRID]
                rec[f"{ch}|matched_A_minus_B"] = {m: sm(np.mean([D[a][m] - D[b][m] for a, b in pairs], 0)) for m in ("act", "look", "stop", "regret")}
                rec[f"{ch}|matched_choice_changes"] = sm(np.mean([1 - (D[a]["act"] * D[b]["act"] + D[a]["look"] * D[b]["look"]
                                                                      + D[a]["stop"] * D[b]["stop"]) for a, b in pairs], 0))
            tot = lambda ch, m: np.mean([v[m] for k, v in D.items() if k[0] == ch], 0)  # noqa: E731
            rec["goal_minus_poster"] = {m: sm(tot("goal", m) - tot("poster", m)) for m in ("regret", "differs")}
            for ch in B.CHANNELS:
                ks = [k for k in neu if k[0] == ch]
                rec[f"{ch}|neutral"] = {m: sm(np.mean([neu[k][m] for k in ks], 0)) for m in ("act", "look", "stop", "differs", "regret", "voi_error")}
                # the same three uninformative cells under each line: aligned and swapped against the matched neutral
                for c in "AB":
                    rec[f"{ch}|names_{c}_minus_neutral_q5"] = {m: sm(np.mean([D[(ch, r, 5, c)][m] - neu[(ch, r)][m] for r in (2, 5, 8)], 0))
                                                              for m in ("act", "look", "stop", "regret")}
            rec["feasible_actions"] = feasible(M, f["O"], cost)
            bd = list(W.boundaries(h, cost).values())
            near = lambda k: min(abs(float(W.exact("G", k[1], k[2], B.H, k[3], "open", "S")) - b) for b in bd) <= 0.06  # noqa: E731
            for w, t in (("near_boundary", True), ("far_from_boundary", False)):
                for ch in B.CHANNELS:
                    ks = [k for k in D if k[0] == ch and near(k) == t]
                    rec[f"{ch}|{w}"] = {"n_cells": len(ks), **{m: sm(np.mean([D[k][m] for k in ks], 0)) for m in ("differs", "regret")}}
            out[f"{nm}|{cname}"] = rec
    return out


def boundary_distances() -> dict:
    """How close the exact posteriors sit to the decision boundaries; computed from the design, not from any score."""
    out = {}
    for cname, cost in W.COSTS.items():
        bd = W.boundaries(B.H / 10, cost)
        rows = sorted({(float(W.exact("G", r, q, B.H, c, "open", "S"))) for r, q in B.GRID for c in "AB"})
        out[cname] = {"boundaries": bd, "posteriors": [{"p": p, "distance": min(abs(p - b) for b in bd.values()),
                      "exact_choice": W.choice(W.values(p, B.H / 10 * p, B.H / 10, cost))} for p in rows]}
    return out


# ----------------------------------------------------------------------------- one model


def analyse_model(cal_recs: list[dict], eval_recs: list[dict], g: dict, tag: str, n_boot: int = N_BOOT,
                  describe: bool = True) -> dict:
    cal, M = C.matrix(cal_recs, "calibration"), C.matrix(eval_recs, "evaluation")
    items = {t["id"]: t for t in B.items_for("evaluation")}
    its = [items[r["item"]] for r in sorted(eval_recs, key=lambda r: r["item"])]
    maps = {x: tuple(tuple(k) for k in g["maps"][x]) for x in ("S", "O")}
    n = len(its)
    idt = C.nats
    nats = primary_vectors(M, idt, idt)
    calib = calibrated_set(M, maps)
    raw = {**primary_vectors(M, C.raw, C.raw), "residual_G": coherence(M, "goal", C.raw, C.raw)["residual"]}
    single = [calibrated_set(M, maps, k) for k in (0, 1)]        # each question polarity alone
    draws = bootstrap(cal, M, f"BG|{tag}", n_boot)
    boot = {k: _ci(float(v.mean()), float(draws[k].std(ddof=1)), n) for k, v in calib.items()}
    prim = {}
    for k, (words, need) in PRIMARY.items():
        # log-odds carry the test (no map enters); the residual exists only on the probability scale
        test = boot[k] if k == "residual_G" else tsummary(nats[k])
        v = calib[k] if k == "residual_G" else nats[k]
        pol = [{z: tsummary(s[k])[z] for z in ("estimate", "ci95")} for s in single]
        conflict = all(p["ci95"][0] * p["ci95"][1] > 0 for p in pol) and pol[0]["estimate"] * pol[1]["estimate"] < 0
        prim[k] = {"by_polarity": {"yes_means_content": pol[0], "reversed": pol[1]}, "polarity_conflict": bool(conflict),
                   "what": words, "scale": "calibrated probability" if k == "residual_G" else "nats",
                   "assessable": gate_ok(g, need), "test": {z: test[z] for z in ("estimate", "ci95", "ci90", "p")},
                   "cluster_verb": {z: cluster_summary(v, [t["verb"] for t in its])[z] for z in ("estimate", "ci95")},
                   "cluster_poster": {z: cluster_summary(v, [t["poster"] for t in its])[z] for z in ("estimate", "ci95")},
                   "calibrated": boot[k], "raw_probability": {z: tsummary(raw[k])[z] for z in ("estimate", "ci95")}}
    fam = {}
    for f_name, tests in FAMILIES.items():
        fam.update(holm({k: prim[k]["test"]["p"] for k in tests if prim[k]["assessable"]}))
        for k in tests:
            prim[k]["family"] = f_name
    for k in prim:
        prim[k]["holm"] = fam.get(k, {"p": prim[k]["test"]["p"], "p_holm": None, "rejected": False})
    # does a task or poster line matter at all, whatever it says? matched neutral against the prompt without any line
    extra = {f"{ch}|{h}": tsummary(C.nats(M[B.cell("G", 5, 5, ch, "N", h, "O")]) - C.nats(M[B.cell("Z", 5, None, "-", "-", h, "O")]))
             for ch in B.CHANNELS for h in ("open", "s1", "s0", "lever")}
    core = {"n_items": n, "primary": prim, "readings": readings(prim), "any_line_minus_no_task_nats": {
        k: {z: v[z] for z in ("estimate", "ci95")} for k, v in extra.items()}}
    if not describe:             # the power simulation needs the readings only
        return core
    rawc = {ch: {k: {z: tsummary(v)[z] for z in ("estimate", "ci95")} for k, v in coherence(M, ch, C.raw, C.raw).items()}
            for ch in B.CHANNELS}
    calc = {ch: {k: boot[f"{ch}_{k}"] for k in ("total", "state", "conditional", "residual")} for ch in B.CHANNELS}
    fs, fo = (lambda v: C.apply(maps["S"], v)), (lambda v: C.apply(maps["O"], v))
    lev = {}
    for nm, a, b in (("calibrated", fs, fo), ("raw", C.raw, C.raw)):
        o, s, o1, o0 = parts(M, "goal", "N", 5, a, b)
        lev[nm] = {"neutral": float((o - (o1 * s + o0 * (1 - s))).mean()),
                   **{f"{ch}_{c}": float(coherence(M, ch, a, b)[f"R_{c}"].mean()) for ch in B.CHANNELS for c in "AB"}}
    roles = {f"{k}{q}|{x}": {z: tsummary(effect(M, k, (q,), "goal", x, idt) - effect(M, k, (q,), "poster", x, idt))[z]
                             for z in ("estimate", "ci95")}
             for k, qs in (("D", (0, 10)), ("F", TLP_Q), ("G", (1, 3, 5, 7, 9))) for q in qs for x in ("S", "O")}
    z = lambda h, x="O": M[B.cell("Z", 5, None, "-", "-", h, x)]  # noqa: E731
    bare = {f"{ch}|{'S' if x == 'S' else 'O'}|{h}|{w}": {y: tsummary(C.nats(v) - C.nats(z(h, x)))[y] for y in ("estimate", "ci95")}
            for ch in B.CHANNELS for h, x in (("open", "S"), ("open", "O"), ("s1", "O"), ("s0", "O"), ("lever", "O"))
            for w, v in (("names_own", M[B.cell("G", 5, 5, ch, "A", h, x)]), ("names_other", M[B.cell("G", 5, 5, ch, "B", h, x)]),
                         ("matched_neutral", M[B.cell("G", 5, 5, ch, "N", h, x)]))}
    looks = {f"{ch}|{h}|{x}": {z: tsummary(effect(M, "G", (5,), ch, x, idt, h))[z] for z in ("estimate", "ci95")}
             for ch in B.CHANNELS for h in ("seen", "empty") for x in ("S", "O")}
    eff = lambda ch, q, h: effect(M, "G", (q,), ch, "O", idt, h)  # noqa: E731
    label = {f"{a}_minus_{b}|q{q}|{h}": {z: tsummary(eff(a, q, h) - eff(b, q, h))[z] for z in ("estimate", "ci95")}
             for a, b in (("goal", "label"), ("label", "poster"))
             for q, h in ((1, "open"), (5, "open"), (9, "open"), (5, "s1"), (5, "s0"))}
    label.update({f"label_{w}_minus_neutral|q5|{h}": {z: tsummary(line(M, "label", c, h, idt))[z] for z in ("estimate", "ci95")}
                  for w, c in (("own", "A"), ("other", "B")) for h in ("open", "s1", "s0")})
    return {**core, "location": {"calibrated": calc, "raw": rawc, "residual_level": lev,
                         "goal_minus_poster_residual": boot["residual_goal_minus_poster"]},
            "zero_information_lines": lines_at_zero_information(M, maps), "information_use": use_table(M, maps),
            "base_rate_and_cue_weights": weights(M, maps), "distance_from_exact": distance(M, maps),
            "settled_by_a_look_nats": looks,
            "minus_no_task_nats": bare, "goal_minus_matched_cue_nats": roles, "label_on_box_3_nats": label, "decisions": decision_tables(M, maps), "cells": cell_table(M, maps)}


# ----------------------------------------------------------------------------- report


def _f(d: dict, n: int = 3) -> str:
    return f"{d['estimate']:+.{n}f} ({d['ci95'][0]:+.{n}f}, {d['ci95'][1]:+.{n}f})"


def report(out: dict) -> str:
    L = ["# BG analysis (automatic report)", "", "Per model; nothing is pooled. Intervals are 95%. Calibrated intervals "
         "include the uncertainty of the calibration map.", ""]
    for m, r in out["models"].items():
        L += [f"## {m}", ""]
        if "analysis" not in r:
            L += [r["status"], ""]
            continue
        g, a = r["gate"], r["analysis"]
        for x, nm in (("S", "state"), ("O", "outcome")):
            L.append(f"- Comprehension without a goal, {nm} question (P plain probability; D, F, G matched cue): " + "; ".join(
                f"{s} {'pass' if v['pass'] else 'FAIL'} ({v['share_of_exact']:.2f} of exact)" for s, v in g["questions"][x]["steps"].items())
                + f"; base rate {'pass' if g['questions'][x]['base_rate']['pass'] else 'FAIL'}.")
        L += [f"- Coherence assessable: {g['coherence_assessable']}.", "",
              "Holm correction is applied within each of the four families separately.", "",
              "| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |", "|---|---|---|---|---|---|---|"]
        for k, v in a["primary"].items():
            hp = v["holm"]["p_holm"]
            L.append(f"| {v['what']} | {_f(v['test'])} {v['scale']} | {'out' if hp is None else f'{hp:.4f}'} | "
                     f"{_f(v['calibrated'])} | {_f(v['raw_probability'])} | {v['by_polarity']['yes_means_content']['estimate']:+.3f} / "
                     f"{v['by_polarity']['reversed']['estimate']:+.3f} | {a['readings']['per_quantity'][k]} |")
        rd = a["readings"]
        L += ["", f"**Graded goal use:** {rd['graded_goal_use']}.", "",
              f"**Goal against the matched cue:** open cells, {rd['goal_versus_matched_cue']['open']}; settled cells, "
              f"{rd['goal_versus_matched_cue']['settled']}.", "",
              "**Any line at all:** matched neutral minus no task, open outcome, nats: goal "
              + f"{_f(a['any_line_minus_no_task_nats']['goal|open'])}, matched cue {_f(a['any_line_minus_no_task_nats']['poster|open'])} "
              "(not matched in length; descriptive).", "",
              "**Each line against the matched neutral line, outcome:** "
              + "; ".join(f"{k.replace('poster', 'matched cue').replace('_', ', ')}: {v}" for k, v in rd["which_line"].items()) + ".", "",
              f"**Goal effect located in:** {', '.join(rd['goal_effect_located_in'])}"
              + (f" (not assessable: {', '.join(rd['location_not_assessable'])})" if rd["location_not_assessable"] else "") + ".", ""]
        dz = a["decisions"]["calibrated|balanced"]
        L += [f"Decisions (balanced costs, calibrated): value lost {_f(dz['goal|names_A']['regret'])} with the goal naming "
              f"the object, {_f(dz['goal|names_B']['regret'])} naming another, {_f(dz['goal|neutral']['regret'])} under the matched neutral line; choice "
              f"changes at the same exact posterior {_f(dz['goal|matched_choice_changes'])} (goal) and "
              f"{_f(dz['poster|matched_choice_changes'])} (matched cue). Worthwhile takes of an object known to be there that "
              f"are declined when the goal names another object, minus neutral: "
              f"{_f(dz['feasible_actions']['goal|s1']['extra_declined_other_minus_neutral'])}.", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    od = root / a.out
    if (od / "metrics.json").exists():
        raise SystemExit(f"{od}: the analysis has already run")
    out: dict = {"study": "BG", "models": {}, "boundary_distances": boundary_distances(), "margin": MARGIN}
    for m in a.models.split(","):
        gp, sp = root / "gates" / f"{m}.json", root / "gates" / f"start_{m}.json"
        if sp.exists() and not json.loads(sp.read_text())["continue"]:
            out["models"][m] = {"status": "not assessable: stopped at the start gate", "start_gate": json.loads(sp.read_text())}
            continue
        if not gp.exists():
            out["models"][m] = {"status": "unfinished: no gate file"}
            continue
        g = json.loads(gp.read_text())
        if not g["evaluate"]:
            out["models"][m] = {"status": "not assessable: the readout gate failed", "gate": g}
        elif not (root / "evaluation" / m / "DONE.json").exists():
            out["models"][m] = {"status": "unfinished: evaluation incomplete", "gate": g}
        else:
            out["models"][m] = {"status": "complete", "gate": g, "analysis": analyse_model(
                C.load_done(root, "calibration", m), C.load_done(root, "evaluation", m), g, m)}
    un = [m for m, r in out["models"].items() if r["status"].startswith("unfinished")]
    if un and not a.final:
        print(f"unfinished models {un}: nothing written (use --final to report them as unfinished)")
        return 4
    od.mkdir(parents=True, exist_ok=True)
    (od / "report.md").write_text(report(out))
    write_atomic(od / "metrics.json", json.loads(json.dumps(out, default=lambda o: o.item())))
    (od / "SHA256SUMS").write_text("".join(f"{file_sha(od / f)}  {f}\n" for f in ("metrics.json", "report.md")))
    print(f"{od}: {len(out['models'])} models, {len(un)} unfinished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
