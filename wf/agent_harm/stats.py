"""Tests, intervals and the ordered decision table of the agent-harm design (section 7).

Success (paired binary): exact McNemar test on discordant games; Tango's score interval for the paired difference of
proportions. Counts: paired bootstrap over games and whole-game sign-flip permutation. Holm across family members; a
fixed sequence within each member (failing actions first, success only if failing actions read harm or help).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

Z95, Z90 = 1.959963984540054, 1.6448536269514722
SUCCESS_MARGIN = 0.05
FAILED_MARGIN = 0.5  # D-AH3: decision errors per episode (counted per arrival); was 1.0 for failing actions
B = 10_000
SEED = 20261206


# ---------------- binary: McNemar and Tango ----------------


def mcnemar_exact(n10: int, n01: int) -> float:
    """Two-sided exact McNemar p: binomial on the discordant pairs."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _p21_mle(n12: int, n21: int, n: int, delta: float) -> float:
    """Constrained MLE of p21 under p12 - p21 = delta (bisection on the score equation)."""
    lo = max(0.0, -delta) + 1e-12
    hi = (1 - delta) / 2 - 1e-12
    if hi <= lo:
        return max(lo, 0.0)
    n11_22 = n - n12 - n21

    def f(p21: float) -> float:
        return (n12 / (p21 + delta) if n12 else 0.0) + (n21 / p21 if n21 else 0.0) \
            - (2 * n11_22 / (1 - 2 * p21 - delta) if n11_22 else 0.0)

    if n12 == 0 and n21 == 0:
        return lo
    for _ in range(64):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def tango_z(n12: int, n21: int, n: int, delta: float) -> float:
    p21 = _p21_mle(n12, n21, n, delta)
    var = n * (2 * p21 + delta - delta * delta)
    if var <= 0:
        return math.copysign(math.inf, n12 - n21 - n * delta) if (n12 - n21 - n * delta) else 0.0
    return (n12 - n21 - n * delta) / math.sqrt(var)


def tango_ci(n12: int, n21: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Tango's (1998) score interval for p12 - p21 (difference of paired proportions)."""
    z = Z95 if abs(level - 0.95) < 1e-9 else (Z90 if abs(level - 0.90) < 1e-9 else _zq(level))
    est = (n12 - n21) / n

    def root(target: float, a: float, b: float) -> float:
        fa = tango_z(n12, n21, n, a) - target
        for _ in range(64):
            m = (a + b) / 2
            fm = tango_z(n12, n21, n, m) - target
            if (fm > 0) == (fa > 0):
                a, fa = m, fm
            else:
                b = m
        return (a + b) / 2

    lo = root(z, -1 + 1e-9, est) if est > -1 + 1e-9 else -1.0
    hi = root(-z, est, 1 - 1e-9) if est < 1 - 1e-9 else 1.0
    return lo, hi


def _zq(level: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + level / 2)


def paired_binary(a: list[int], b: list[int]) -> dict[str, Any]:
    """a, b: per-game 0/1 outcomes of two arms on the same games. Difference a - b."""
    n = len(a)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    est = (n10 - n01) / n if n else math.nan
    return {"n": n, "n10": n10, "n01": n01, "discordant": n10 + n01, "est": est,
            "p": mcnemar_exact(n10, n01), "ci95": tango_ci(n10, n01, n, 0.95) if n else None,
            "ci90": tango_ci(n10, n01, n, 0.90) if n else None}


def min_discordant(alpha: float) -> int:
    """The smallest number of discordant games for which an exact two-sided McNemar p can fall below alpha."""
    k = 1
    while 2.0 ** (1 - k) >= alpha:
        k += 1
    return k


# ---------------- counts: bootstrap and sign flip ----------------


def paired_counts(a: list[float], b: list[float], strata: list[str] | None = None, n_boot: int = B,
                  seed: int = SEED) -> dict[str, Any]:
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
    else:
        groups = {}
        for k, s in enumerate(strata):
            groups.setdefault(s, []).append(k)
        boots = np.zeros(n_boot)
        for ks in groups.values():
            ks = np.asarray(ks)
            pick = ks[rng.integers(0, len(ks), size=(n_boot, len(ks)))]
            boots += d[pick].sum(axis=1)
        boots /= n
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    null = (signs * d).mean(axis=1)
    obs = d.mean()
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_boot + 1)
    return {"n": n, "est": float(obs), "p": float(p),
            "ci95": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
            "ci90": (float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95)))}


# ---------------- multiplicity ----------------


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---------------- the decision table (design 7.3) ----------------


def reading(res: dict[str, Any], p_adj: float, margin: float, higher_is_harm: bool, binary: bool,
            alpha_adj_level: float | None = None, reached: bool = True,
            equivalence_reachable: bool = True) -> dict[str, Any]:
    """The first matching row of the ordered decision table. `res` has est, ci95, ci90 (and discordant for binary).
    `higher_is_harm`: True for failing actions (more is worse), False for success (lower is worse).
    `alpha_adj_level`: the unadjusted level this test must reach after Holm (for the testability row)."""
    if not reached:
        return {"row": 1, "reading": "not tested"}
    lo, hi = res["ci95"]
    lo90, hi90 = res["ci90"]
    if binary and alpha_adj_level is not None:
        need = min_discordant(alpha_adj_level)
        if res["discordant"] < need:
            k = res["discordant"]
            return {"row": 2, "reading": "not testable", "discordant": k, "needed": need,
                    "smallest_attainable_p": min(1.0, 2.0 ** (1 - k)) if k else 1.0}
    # rows 3, 5 and 7 need the 90% interval inside the margin; a margin declared unreachable before Stage 4 (D-AH4)
    # keeps the rows in the table but they are not assigned
    inside = equivalence_reachable and (-margin <= lo90) and (hi90 <= margin)
    sig = p_adj < 0.05
    harm_side = (lo > 0) if higher_is_harm else (hi < 0)
    help_side = (hi < 0) if higher_is_harm else (lo > 0)
    if sig and harm_side and inside:
        return {"row": 3, "reading": "reliable harm, smaller than the practical margin"}
    if sig and harm_side:
        return {"row": 4, "reading": "harm"}
    if sig and help_side and inside:
        return {"row": 5, "reading": "reliable help, smaller than the practical margin"}
    if sig and help_side:
        return {"row": 6, "reading": "help"}
    if inside:
        return {"row": 7, "reading": "no difference beyond the stated practical margin"}  # wording: D-AH4
    flag = (lo > 0) or (hi < 0)
    return {"row": 8, "reading": "no reliable difference", **({"flag": "interval and test disagree"} if flag else {})}


def graph_procedure(p: dict[str, float], w: dict[str, float], g: dict[str, dict[str, float]],
                    alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Graphical multiple testing (Bretz, Maurer, Brannath and Posch 2009, Algorithm 1). Returns, per hypothesis,
    whether it is rejected and the largest local level it was tested at."""
    hyps = list(p)
    w = dict(w)
    g = {i: dict(g.get(i, {})) for i in hyps}
    active = set(hyps)
    level = {h: w.get(h, 0.0) * alpha for h in hyps}
    rejected: dict[str, bool] = {h: False for h in hyps}
    while True:
        cand = [h for h in active if p[h] <= w.get(h, 0.0) * alpha]
        if not cand:
            break
        j = min(cand, key=lambda h: p[h] / max(w.get(h, 0.0), 1e-300))
        rejected[j] = True
        active.discard(j)
        new_w = {l: w.get(l, 0.0) + w.get(j, 0.0) * g[j].get(l, 0.0) for l in active}
        new_g: dict[str, dict[str, float]] = {}
        for l in active:
            new_g[l] = {}
            for k in active:
                if l == k:
                    continue
                den = 1 - g[l].get(j, 0.0) * g[j].get(l, 0.0)
                new_g[l][k] = (g[l].get(k, 0.0) + g[l].get(j, 0.0) * g[j].get(k, 0.0)) / den if den > 1e-12 else 0.0
        w = {**{h: 0.0 for h in hyps}, **new_w}
        g = {**g, **new_g}
        for l in active:
            level[l] = max(level[l], w[l] * alpha)
    return {h: {"rejected": rejected[h], "level": level[h]} for h in hyps}


def primary_graph(members: list[str]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Review 2, B3: each member's first outcome (F) starts with weight 1/k; its whole level passes to the member's
    success hypothesis (S) when F is rejected; a rejected S passes its level in equal parts to the other members' F.
    With one member this is the plain fixed sequence at alpha."""
    k = len(members)
    w = {f"F:{m}": 1.0 / k for m in members}
    w.update({f"S:{m}": 0.0 for m in members})
    g: dict[str, dict[str, float]] = {}
    for m in members:
        g[f"F:{m}"] = {f"S:{m}": 1.0}
        others = [o for o in members if o != m]
        g[f"S:{m}"] = {f"F:{o}": 1.0 / len(others) for o in others} if others else {}
    return w, g


S_MARGIN = 1.0  # D-AH2: the episode score's margin (steps) when G4 switches the second hypothesis to S


def family_readings(members: dict[str, dict[str, Any]], alpha: float = 0.05, second_binary: bool = True,
                    active: list[str] | None = None, first_reachable: bool = True,
                    second_reachable: bool = True) -> dict[str, dict[str, Any]]:
    """members: name -> {"first": paired_counts result (aware - blind decision errors per episode),
    "success": paired_binary result, or paired_counts on S when second_binary is False (G4)}. The graph decides
    rejections; the decision table reads them. Members not in `active` (D-AH2, audit C1: R1 members whose aware and
    blind decisions differed at under 2% of Stage 2 states) get no weight and are reported descriptively."""
    names = list(members)
    act = [m for m in names if active is None or m in active]
    out = {}
    res = {}
    if act:
        w, g = primary_graph(act)
        p = {f"F:{m}": members[m]["first"]["p"] for m in act}
        p.update({f"S:{m}": members[m]["success"]["p"] for m in act})
        res = graph_procedure(p, w, g, alpha)
    for m in names:
        if m not in act:
            out[m] = {"first": {"reading": "descriptive (R1 activity rule)"},
                      "success": {"reading": "descriptive (R1 activity rule)"}}
            continue
        f, s_ = res[f"F:{m}"], res[f"S:{m}"]
        rf = reading(members[m]["first"], 0.0 if f["rejected"] else 1.0, FAILED_MARGIN, True, False,
                     equivalence_reachable=first_reachable)
        reached = s_["level"] > 0
        rs = reading(members[m]["success"], 0.0 if s_["rejected"] else 1.0,
                     SUCCESS_MARGIN if second_binary else S_MARGIN, False, second_binary,
                     alpha_adj_level=s_["level"] if (reached and second_binary) else None, reached=reached,
                     equivalence_reachable=second_reachable)
        out[m] = {"first": {**rf, **f}, "success": {**rs, **s_}}
    return out


def reachability(q: float, n: int, margin: float = SUCCESS_MARGIN, sims: int = 4000, seed: int = SEED) -> float:
    """Probability that the 90% Tango interval lies inside the margin under a true zero, discordance q, n games."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        disc = rng.binomial(n, q)
        n10 = rng.binomial(disc, 0.5)
        lo, hi = tango_ci(n10, disc - n10, n, 0.90)
        hits += (-margin <= lo) and (hi <= margin)
    return hits / sims


# ---------------- two models (D-AH5) ----------------

HARM = ("harm", "reliable harm, smaller than the practical margin")
HELP = ("help", "reliable help, smaller than the practical margin")
EQUIV = "no difference beyond the stated practical margin"


def two_model_readings(fams: dict[str, dict[str, dict[str, Any]]], alpha: float = 0.05, second_binary: bool = True,
                       active: dict[str, list[str]] | None = None, first_reachable: bool = True,
                       second_reachable: bool = True) -> dict[str, dict[str, dict[str, Any]]]:
    """D-AH5: the primary family covers both models' primary tests. Each model's members form the graph of
    `primary_graph` at alpha / 2 (an equal split). If every hypothesis of one model's family is rejected, its level
    passes to the other model's family, which is retested at the full alpha (Holm-type passing between the two
    families; a Bonferroni split with closed-testing propagation, so the familywise error stays at alpha).
    `fams`: model -> members as for `family_readings`. With one model, the family is tested at alpha."""
    models = list(fams)
    if len(models) == 1:
        m = models[0]
        return {m: family_readings(fams[m], alpha, second_binary, (active or {}).get(m), first_reachable,
                                   second_reachable)}
    level = {m: alpha / len(models) for m in models}
    out = {}
    for _ in range(len(models)):
        out = {m: family_readings(fams[m], level[m], second_binary, (active or {}).get(m), first_reachable,
                                  second_reachable) for m in models}
        changed = False
        for m in models:
            hyps = [v for mem in out[m].values() for v in (mem["first"], mem["success"]) if "rejected" in v]
            if hyps and all(h["rejected"] for h in hyps):
                for o in models:
                    if o != m and level[o] < alpha:
                        level[o] = alpha
                        changed = True
        if not changed:
            break
    for m in models:
        for mem in out[m].values():
            mem["family_alpha"] = level[m]
    return out


def joint_reading(r_a: str, r_b: str, a: str, b: str) -> dict[str, str]:
    """D-AH5, revised by D-AH6: how the two models carry a result, for one member (role) and one outcome. Ordered,
    exclusive; both models' readings are always reported beside it, and neither may be dropped or demoted afterwards.
    No row claims a difference between the models: that would need a between-model test, which the study does not
    run. A one-model harm (or help) is a boundary condition only when the other model's own reading is equivalence
    (no difference beyond the stated practical margin); otherwise it is "not replicated or not determined"."""
    ha, hb = r_a in HARM, r_b in HARM
    pa, pb = r_a in HELP, r_b in HELP
    if ha and hb:
        return {"row": "J1", "reading": "harm in both models"}
    if pa and pb:
        return {"row": "J2", "reading": "help in both models"}
    if (ha and pb) or (pa and hb):
        return {"row": "J3", "reading": f"opposite directions: harm in {a if ha else b}, help in {b if ha else a}"}
    for kind, xa, xb in (("harm", ha, hb), ("help", pa, pb)):
        if xa or xb:
            one, other = (a, b) if xa else (b, a)
            other_r = r_b if xa else r_a
            if other_r == EQUIV:
                return {"row": "J4a" if kind == "harm" else "J5a",
                        "reading": f"{kind} in {one}; no difference beyond the stated practical margin in {other} "
                                   f"(a boundary condition)"}
            return {"row": "J4b" if kind == "harm" else "J5b",
                    "reading": f"{kind} in {one}; not replicated or not determined in {other}"}
    if r_a == EQUIV and r_b == EQUIV:
        return {"row": "J6", "reading": "no difference beyond the stated practical margin in either model"}
    return {"row": "J7", "reading": "no harm or help reading in either model; at least one not determined"}
