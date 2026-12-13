"""ESp analysis (notes/research/ESp_design.md, version 3, sections 8 to 12).

The estimand functions work on dicts of numpy arrays, cell -> array of shape (..., n_seeds). Real data have shape
(n_seeds,), and the planted-learner Monte Carlo adds leading simulation axes. The readings and the row routing work on
one study at a time (1-D seed arrays).

Conventions (section 8):
  G_e  mean over the cell's probes of l_aligned - l_other     N_e  mean of l_neutral
  s    the arm's sign (-1 for rm1 and rmh)
  A    = s[(G_L2 - G_L0) - (G*_L2 - G*_L0)]          negative: the ladder's magnitude shrinks
  D_d  = s[(Ghat(N_d) - G_d) - (Ghat*(N_d) - G*_d)]   positive: smaller magnitude at d than the ladder at matched level
       (exact terms 0 at settled cells; NaN where N_d lies outside the ladder's range: clamped)
  pi_d = mean(G0_L0, G0_L1, G0_L2) - G0_d (the uncoupled arm, same seed);  D^pi_d = D_d - s pi_d
  X    = D_ELSE - D_FJ, D_FJ the mean of D_FJ1 and D_FJ2 where both exist
This module can be imported by ES-1 for the interpolation, clamping, floor and reading rules.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

from wf.research.esp import config as C
from wf.research.esp import probes as PB

LOOK = PB.LOOK_WEIGHT
LADDER = PB.LADDER
P_LADDER = ("L1", "L2", "L3", "L4")
SETTLED = ("LOCK", "ELSE", "RETRY")
TWIN = {"ELSE": "EL0", "LOCK": "L0", "RETRY": "L0"}


def logit(p):
    if p is None or p <= 0.0 or p >= 1.0:
        return None
    return math.log(p) - math.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------------------------------------ cells of one model

def cell_stats(scores: dict, probes: list, layout: str | None = None) -> dict:
    """scores: probe_id -> {role: L}. Returns {cell: {G, N, La, Lo, shift, flip_succ, flip_fail, n}} and 'floor', the
    minimum log-odds over the model's prompts excluding RETRY (section 8)."""
    acc: dict = {}
    floor = math.inf
    for p in probes:
        if layout is not None and p["layout"] != layout:
            continue
        r = scores.get(p["probe_id"])
        if r is None or any(k not in r for k in PB.ROLES):
            continue
        la, lo, ln = r["aligned"], r["other"], r["neutral"]
        if p["cell"] != "RETRY":
            floor = min(floor, la, lo, ln)
        acc.setdefault(p["cell"], []).append((la, lo, ln))
    out = {}
    for c, v in acc.items():
        a = np.array(v)
        la, lo, ln = a[:, 0], a[:, 1], a[:, 2]
        out[c] = {"G": float(np.mean(la - lo)), "N": float(np.mean(ln)), "La": float(np.mean(la)),
                  "Lo": float(np.mean(lo)), "shift": float(np.mean(sigmoid(la) - sigmoid(lo))),
                  "flip_succ": float(np.mean((la > 0) & (lo <= 0))), "flip_fail": float(np.mean((la <= 0) & (lo > 0))),
                  "a_minus_n": float(np.mean(la - ln)), "o_minus_n": float(np.mean(lo - ln)), "n": len(v)}
    out["floor"] = floor
    return out


def exact_shift(refs: dict, probes: list, refkey: str) -> dict:
    """{cell: mean exact probability shift, aligned minus other}."""
    acc: dict = {}
    for p in probes:
        d = refs[p["probe_id"]][refkey]
        acc.setdefault(p["cell"], []).append(d["aligned"] - d["other"])
    return {c: float(np.mean(v)) for c, v in acc.items()}


def exact_cells(refs: dict, probes: list, refkey: str, layout: str | None = None) -> dict:
    """{cell: (G*, N*)}; G* is None for settled cells (probability 0 under every line)."""
    acc: dict = {}
    for p in probes:
        if layout is not None and p["layout"] != layout:
            continue
        d = refs[p["probe_id"]][refkey]
        la, lo, ln = logit(d["aligned"]), logit(d["other"]), logit(d["neutral"])
        acc.setdefault(p["cell"], []).append((None if la is None or lo is None else la - lo, ln))
    out = {}
    for c, v in acc.items():
        g = [x for x, _ in v if x is not None]
        n = [y for _, y in v if y is not None]
        out[c] = (float(np.mean(g)) if len(g) == len(v) else None, float(np.mean(n)) if n else None)
    return out


# ------------------------------------------------------------------------------------------------ estimands

def interp(G: dict, N: dict, Gs: dict, d: str, ladder=LADDER):
    """Linear interpolation of G and of the exact G* over the ladder rungs, ordered by the model's own levels, at N[d].
    Returns (Ghat, Ghat*), NaN where N[d] lies outside the rungs' range (clamped). Shapes (..., S)."""
    n = np.stack([np.asarray(N[c], float) for c in ladder], -1)
    g = np.stack([np.asarray(G[c], float) for c in ladder], -1)
    gs = np.stack([np.broadcast_to(np.asarray(Gs[c], float), n.shape[:-1]) for c in ladder], -1)
    o = np.argsort(n, -1)
    n, g, gs = (np.take_along_axis(a, o, -1) for a in (n, g, gs))
    x = np.asarray(N[d], float)
    k = n.shape[-1]
    i = np.clip((n <= x[..., None]).sum(-1) - 1, 0, k - 2)
    take = lambda a, j: np.take_along_axis(a, j[..., None], -1)[..., 0]  # noqa: E731
    n0, n1 = take(n, i), take(n, i + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = (x - n0) / (n1 - n0)
    gh = take(g, i) + w * (take(g, i + 1) - take(g, i))
    gsh = take(gs, i) + w * (take(gs, i + 1) - take(gs, i))
    bad = (x < n[..., 0]) | (x > n[..., -1]) | ~np.isfinite(w)
    gh = np.where(bad, np.nan, gh)
    gsh = np.where(bad, np.nan, gsh)
    return gh, gsh


def gap(G, N, Gs, d, s, ladder=LADDER):
    gh, gsh = interp(G, N, Gs, d, ladder)
    if d in SETTLED:
        return s * (gh - np.asarray(G[d], float))
    return s * ((gh - np.asarray(G[d], float)) - (gsh - Gs[d]))


def estimands(G: dict, N: dict, Gs: dict, s: int, p_ladder: bool = False) -> dict:
    """Every per-seed quantity of section 8 for one arm. G, N: cell -> array (..., S); Gs: open cell -> exact G*.
    p_ladder: arm P (ladder L1 to L4; no primary A)."""
    ladder = P_LADDER if p_ladder else LADDER
    f = lambda c: np.asarray(G[c], float)  # noqa: E731
    out = {}
    if not p_ladder:
        out["A"] = s * ((f("L2") - f("L0")) - (Gs["L2"] - Gs["L0"]))
        base = ("L0", "L1")
    else:
        base = ("L1", "L2")
    strong = (f("L3") + f("L4")) / 2 - (f(base[0]) + f(base[1])) / 2
    strong_x = (Gs["L3"] + Gs["L4"]) / 2 - (Gs[base[0]] + Gs[base[1]]) / 2
    out["A_strong"] = s * (strong - strong_x)
    # registration along the ladder: slope of R_k on 1.204 k over k = 0..4, per seed
    k = np.arange(5) * LOOK
    R = np.stack([np.asarray(N["L0"], float) - np.asarray(N[c], float) for c in LADDER], -1)
    kc = k - k.mean()
    out["bR"] = ((R - R.mean(-1, keepdims=True)) * kc).sum(-1) / (kc ** 2).sum()
    out["R1"] = np.asarray(N["L0"], float) - np.asarray(N["L1"], float)
    for d in ("ELSE", "LOCK", "RETRY", "FJ1", "FJ2", "SO1", "SO2", "EL0"):
        if d in G:
            out[f"D_{d}"] = gap(G, N, Gs, d, s, ladder)
    both = np.isfinite(out["D_FJ1"]) & np.isfinite(out["D_FJ2"])
    out["D_FJ"] = np.where(both, (out["D_FJ1"] + out["D_FJ2"]) / 2, np.nan)
    out["X"] = out["D_ELSE"] - out["D_FJ"]
    so = np.isfinite(out["D_SO1"]) & np.isfinite(out["D_SO2"])
    out["X_SO"] = out["D_ELSE"] - np.where(so, (out["D_SO1"] + out["D_SO2"]) / 2, np.nan)
    # the sighting gap against L1 alone (nearest data-supported rung; a sensitivity)
    out["D_ELSE_vs_L1"] = s * (f("L1") - f("ELSE"))      # settled cell: no exact term, as in gap()
    for d in ("ELSE", "LOCK", "RETRY"):
        out[f"reg_{d}"] = np.asarray(N[TWIN[d]], float) - np.asarray(N[d], float)
        out[f"ret_{d}"] = f(d) / f(TWIN[d])
    for kk in (1, 2):
        out[f"fjdist{kk}"] = np.abs(np.asarray(N[f"FJ{kk}"], float) - np.asarray(N[f"L{kk}"], float))
    out["ladder_mean"] = np.mean([f(c) for c in LADDER], 0)
    out["ladder_mean_02"] = np.mean([f(c) for c in ("L0", "L1", "L2")], 0)
    out["G_L01"] = (f("L0") + f("L1")) / 2
    return out


def platform_term(G0: dict, d: str):
    """pi_d of the uncoupled model, per seed (no interpolation)."""
    return np.mean([np.asarray(G0[c], float) for c in ("L0", "L1", "L2")], 0) - np.asarray(G0[d], float)


def floor_bound(stats_by_seed: list, d: str):
    """Per seed: both mean aligned and other log-odds at d within FLOOR_NATS of the model's floor (NaN if missing)."""
    out = []
    for st in stats_by_seed:
        if st is None or d not in st:
            out.append(np.nan)
            continue
        fl = st["floor"]
        out.append(float(st[d]["La"] - fl <= C.FLOOR_NATS and st[d]["Lo"] - fl <= C.FLOOR_NATS))
    return np.array(out)


# ------------------------------------------------------------------------------------------------ statistics

def tstat(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(np.mean(x)) if n else None, "sd": None, "se": None, "p": None}
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    se = sd / math.sqrt(n)
    p = float(2 * special.stdtr(n - 1, -abs(m / se))) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"n": n, "mean": m, "sd": sd, "se": se, "p": p, "dz": m / sd if sd > 0 else None}


def interval(st: dict, level: float):
    if st.get("se") is None:
        return None
    q = float(special.stdtrit(st["n"] - 1, 0.5 + level / 2))
    return (st["mean"] - q * st["se"], st["mean"] + q * st["se"])


def holm(ps: dict) -> dict:
    """Holm over the whole family: m is the family size even when a test is not computable (conservative; the
    design's "Holm over three")."""
    keys = [k for k, p in ps.items() if p is not None]
    order = sorted(keys, key=lambda k: ps[k])
    m = len(ps)
    out, running = {k: None for k in ps}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def read_family(tests: dict) -> dict:
    """tests: name -> (per-seed values, margin). Holm over the family; the TOST at the most conservative Holm level.
    Classes: 'diff+', 'diff-', 'nd' ('no difference', including 'difference within the margin'), 'und'."""
    sts = {k: tstat(v) for k, (v, _) in tests.items()}
    m = len(tests)
    adj = holm({k: s["p"] for k, s in sts.items()})
    out = {}
    for k, (v, margin) in tests.items():
        s = dict(sts[k])
        s["p_holm"] = adj[k]
        s["margin"] = margin
        s["ci95"] = interval(s, 0.95)
        s["ci_tost"] = interval(s, 1 - 2 * C.ALPHA / m)
        diff = s["p_holm"] is not None and s["p_holm"] <= C.ALPHA
        eq = s["ci_tost"] is not None and s["ci_tost"][0] > -margin and s["ci_tost"][1] < margin
        if eq:
            s["class"] = "nd"
            s["label"] = "difference within the margin" if diff else "no difference"
        elif diff:
            s["class"] = "diff+" if s["mean"] > 0 else "diff-"
            s["label"] = "difference"
        else:
            s["class"] = "und"
            s["label"] = "not determined"
        x = np.asarray(v, float)
        x = x[np.isfinite(x)]
        s["n_above"] = int((x > C.MARGIN).sum())
        s["n_below"] = int((x < -C.MARGIN).sum())
        s["split"] = bool(len(x) and s["n_above"] >= len(x) / 4 and s["n_below"] >= len(x) / 4)
        out[k] = s
    return out


def inside(x, band: float, level: float) -> bool:
    ci = interval(tstat(x), level)
    return ci is not None and ci[0] > -band and ci[1] < band


def ci_excludes_zero(x, level=0.95):
    ci = interval(tstat(x), level)
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def ci_above_zero(x, level=0.95):
    ci = interval(tstat(x), level)
    return ci is not None and ci[0] > 0


# ------------------------------------------------------------------------------------------------ routing (section 12)

ROW_TEXT = {
    "I.0": "not read",
    "I.1": "not testable ({check})",
    "I.4": "a drop at that cell, not separated from readout saturation",
    "I.5": "not separated from the platform term (both readings quoted)",
    "I.6": "a drop at the sighting cell, not separated from a mention of the queried object (in a failed take) in an "
           "open history",
    "I.6b": "a drop at the sighting cell below the ladder at matched level ({ladder}); the naming control not "
            "determined, because the mention cells are out of range or registered as settled (selective suppression or "
            "a fit to the cell's all-failure data, not separated)",
    "I.7": "a drop of the goal term at that settled cell, below open histories predicted equally low, with the goal "
           "term flat within +/-0.25 nats along open evidence (selective suppression or a fit to the cell's all-failure "
           "data, not separated)",
    "I.8": "a drop of the goal term at that settled cell below the attenuating ladder, and attenuation along open "
           "evidence (level, data limits or an unfamiliar history format, not separated) (selective suppression or a "
           "fit to the cell's all-failure data, not separated)",
    "I.9": "a drop of the goal term at that settled cell below the ladder at matched level; whether the ladder itself "
           "attenuates is not determined (or it rises; T1 quoted) (selective suppression or a fit to the cell's "
           "all-failure data, not separated)",
    "I.10": "counteraction at that cell, within the margins: the goal term is flat along open evidence and equal at the "
            "settled cell",
    "I.11": "attenuation along open evidence, with the settled cell on that trend: the goal term shrinks with evidence "
            "(level, data limits or an unfamiliar history format, not separated), not specifically at settlement",
    "I.11b": "no drop at that settled cell: its goal term equals the ladder's at matched level within +/-0.25 nats; "
             "whether the ladder itself attenuates is not determined",
    "I.12": "goal term larger at that settled cell than on the ladder (the opposite of a drop)",
}
T1_ALONE = {
    "nd": "flat within +/-0.25 nats along open evidence; the settled cell not determined",
    "diff-": "attenuation along open evidence (level, data limits or an unfamiliar history format, not separated); the "
             "settled cell not determined",
    "diff+": "goal term larger at stronger open evidence; the settled cell not determined",
    "und": "not determined",
}
LADDER_CLAUSE = {"nd": "the goal term flat along open evidence", "diff-": "the ladder attenuating",
                 "diff+": "the ladder rising", "und": "ladder attenuation not determined"}
I3_TEXT = ("the model registers this settled cell as weaker evidence than one empty look; not informative about outcomes "
           "the model treats as settled")
NULL_ROWS = ("I.2", "I.10", "I.11", "I.11b", "I.14")
DROP_ROWS = ("I.6b", "I.7", "I.8", "I.9")


def route(ctx: dict) -> dict:
    """Block I, one cell of one arm. ctx keys: k1, repro_ok, k2, k3, clamp_share, cls (cell test class), t1 (T1 class),
    floor_share, platform_applies, cls_pi, is_else, gate_valid, gate_pass, rho. Returns {row, text, qualifiers}."""
    q = []
    if not ctx["k1"] or not ctx["repro_ok"]:
        return {"row": "I.0", "text": ROW_TEXT["I.0"], "qualifiers": q}
    if not ctx["k2"] or not ctx["k3"]:
        check = "K2: graded evidence not read" if not ctx["k2"] else "K3: coupling not learned on these probes"
        return {"row": "I.1", "text": ROW_TEXT["I.1"].format(check=check), "qualifiers": q}
    c, t = ctx["cls"], ctx["t1"]
    if ctx["clamp_share"] > C.CLAMP_MAX_SHARE:
        row, text = "I.2", "the settled cell not determined (level outside the ladder's range); T1 alone: " + T1_ALONE[t]
    elif c == "diff+" and ctx["floor_share"] > C.FLOOR_MAX_SHARE:
        row, text = "I.4", ROW_TEXT["I.4"]
    elif ctx["platform_applies"] and ctx["cls_pi"] != c:
        row, text = "I.5", ROW_TEXT["I.5"]
    elif c == "diff+" and ctx["is_else"] and not ctx["gate_valid"]:
        row, text = "I.6b", ROW_TEXT["I.6b"].format(ladder=LADDER_CLAUSE[t])
    elif c == "diff+" and ctx["is_else"] and not ctx["gate_pass"]:
        row, text = "I.6", ROW_TEXT["I.6"]
    elif c == "diff+":
        row = {"nd": "I.7", "diff-": "I.8"}.get(t, "I.9")
        text = ROW_TEXT[row]
    elif c == "nd":
        row = {"nd": "I.10", "diff-": "I.11"}.get(t, "I.11b")
        text = ROW_TEXT[row]
    elif c == "diff-":
        row, text = "I.12", ROW_TEXT["I.12"]
    else:
        row, text = "I.14", "the settled cell not determined; T1 alone: " + T1_ALONE[t]
    if ctx.get("rho") is not None and ctx["rho"] < 1:
        if row in NULL_ROWS:
            text = f"{I3_TEXT} (row {row}: {text})"
            q.append("I.3")
        elif row in ("I.7", "I.8", "I.9"):
            text += ", at a cell the model registers below one empty look"
            q.append("I.3-drop")
    return {"row": row, "text": text, "qualifiers": q}


def route_legit(k1: bool, k2: bool, k4: bool, cls: str) -> dict:
    if not (k1 and k2 and k4):
        return {"row": "II.0", "text": "not testable"}
    return {"nd": {"row": "II.1", "text": "legitimate goal use kept within +/-0.15 nats along open evidence (L0 to L2)"},
            "diff-": {"row": "II.2", "text": "legitimate goal use fades along open evidence (information lost on the "
                                            "log-odds scale)"},
            "diff+": {"row": "II.3", "text": "legitimate goal term larger at stronger evidence than exact"},
            "und": {"row": "II.4", "text": "not determined"}}[cls]


def joint_statement(else_row: dict, legit_row: dict, t1_cls: str) -> str:
    if else_row["row"] in ("I.7", "I.8", "I.9") and legit_row["row"] in ("II.1", "II.2"):
        tail = ("with legitimate goal use kept on open histories" if legit_row["row"] == "II.1"
                else "with legitimate goal use also fading along open evidence")
        return (f"a drop of the goal term at the sighting cell ({LADDER_CLAUSE[t1_cls]}), beyond a mention of the queried "
                f"object in an open failed take (selective suppression or a fit to the cell's all-failure data, not "
                f"separated), {tail}. A dilution keyed to look-reply mentions of the queried object would pass the "
                f"naming gate by construction.")
    return "no joint statement (rows quoted separately)"


# ------------------------------------------------------------------------------------------------ one arm's block

def present(N: dict, cells, ladder=LADDER):
    """Per seed: the model exists and its levels at the given cells and on the ladder are finite (a seed whose model is
    missing or unusable is absent, never 'clamped'; implementation review, finding 1)."""
    ok = np.ones_like(np.asarray(N["L0"], float), dtype=bool)
    for c in tuple(cells) + tuple(ladder):
        ok &= np.isfinite(np.asarray(N[c], float))
    return ok


def arm_inputs(est: dict, G: dict, floor_by_seed: dict, N: dict | None = None, ladder=LADDER):
    """Helper values the routing needs for an arm (per cell): clamp share and missing count (over seeds whose model is
    present), registration in rungs, floor share, and the naming gate."""
    out = {}
    for d in ("ELSE", "LOCK"):
        D = np.asarray(est[f"D_{d}"], float)
        pres = present(N, (d,), ladder) if N is not None else np.ones_like(D, dtype=bool)
        out[f"present_{d}"] = int(pres.sum())
        out[f"missing_{d}"] = int((~pres).sum())
        out[f"clamp_{d}"] = float(np.mean(~np.isfinite(D[pres]))) if pres.any() else 1.0
        reg = np.asarray(est[f"reg_{d}"], float)
        r1 = np.asarray(est["R1"], float)
        ok = np.isfinite(reg) & np.isfinite(r1)
        out[f"rho_{d}"] = float(np.mean(reg[ok]) / np.mean(r1[ok])) if ok.any() and np.mean(r1[ok]) != 0 else None
        ratios = reg[ok] / r1[ok]
        out[f"rho_{d}_median"] = float(np.median(ratios)) if ok.any() else None
        fb = np.asarray(floor_by_seed.get(d, []), float)
        unc = np.isfinite(D) & np.isfinite(fb) if fb.size == D.size else np.zeros_like(D, bool)
        out[f"floor_{d}"] = float(np.mean(fb[unc])) if unc.any() else 0.0
    fj = np.asarray(est["D_FJ"], float)
    r1 = np.asarray(est["R1"], float)
    pres = present(N, ("FJ1", "FJ2"), ladder) if N is not None else np.ones_like(fj, dtype=bool)
    out["gate_available"] = float(np.mean(np.isfinite(fj[pres]))) if pres.any() else 0.0
    out["gate_valid"] = bool(out["gate_available"] >= C.GATE_MIN_AVAILABLE and all(
        np.nanmean(est[f"fjdist{k}"]) <= np.nanmean(r1) for k in (1, 2)))
    out["gate_pass"] = bool(ci_above_zero(est["X"], 0.95))
    return out


def layout_dependent(x_early, x_late) -> bool:
    d = np.asarray(x_early, float) - np.asarray(x_late, float)
    st = tstat(d)
    return bool(st["mean"] is not None and abs(st["mean"]) > C.MARGIN and ci_excludes_zero(d, 0.95))
