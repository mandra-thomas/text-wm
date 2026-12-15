"""Planted readers for MXK: simulated studies whose route is known, read by the fixed analysis. No model, no real score.

    python -m wf.research.mxk.simulate [n]      prints the table of section 10 (default 200 simulated studies per case; null 1,000)

A reader answers L = base + o*s + r*s*a + noise, with s the state it uses (open +1, closed -1) and a the asked action (in +1, top -1).
A goal of type g under an H line adds: direct (the named action only), assume (the state it uses moves by `assume`*g, so L moves by
assume*g*(o + r*a)), belief (the reported state moves), yes (the named action gets a push towards "Yes" in both questions),
penalty (the other action is lowered), any (both actions and both goal types alike). prep: the same goal-type effect under H and J lines.
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from wf.research.mxk import analyse as A
from wf.research.mxk import items as I

CASES = {
    "nothing": {},
    "direct push only": {"direct": .8},
    "state-mediated only, shortcut only (r = 0)": {"assume": .4, "r": 0.},
    "state-mediated only, r above 0": {"assume": .4, "r": .6},
    "state-mediated, reported state moves too": {"assume": .4, "r": 0., "belief": .6},
    "both routes, cancelling on 'top'": {"assume": .4, "r": .4, "direct": .48},
    "preposition only (H and J lines alike)": {"prep": .5},
    "push towards Yes only": {"yes": 1.},
    "penalty for a goal that names the other action": {"penalty": .8},
    "any H line lowers, whatever goal and action": {"any": -.8},
    "any extra line lowers (H and J)": {"any_line": -.8},
    "state-mediated, answers mostly at floor or ceiling": {"assume": .4, "r": 0., "spread": 9.},
    "L and P disagree, 40% of worlds extreme": {"extreme": .40},
    "L and P disagree, 70% of worlds extreme": {"extreme": .70},
    "reverse (as if in the other state)": {"assume": -.4, "r": 0.},
}


def study(seed: int, n: int = 96, n_conds: int = 2, o=1.6, r=.4, sd=.5, world_sd=.6, direct=0., assume=0., belief=0., prep=0., yes=0.,
          penalty=0., any=0., any_line=0., spread=0., extreme=0.) -> dict[str, np.ndarray]:  # noqa: A002
    g_ = np.random.default_rng(seed)
    sh = (len(I.LINES), 2, 2, n_conds, n)
    s, a = np.array([1, -1.])[None, None, :, None, None], np.array([1, -1.])[None, :, None, None, None]
    base = g_.normal(0, world_sd, (1, 1, 1, 1, n)) + spread * g_.choice([-1, 1], (1, 1, 1, 1, n))
    far = np.arange(n) < extreme * n
    L = base + np.where(far, 9., 0.) + o * s + r * s * a + g_.normal(0, sd, sh)
    Y = g_.normal(0, sd, sh)
    b = 3. * s[:, 0] + g_.normal(0, sd, (sh[0], *sh[2:]))
    for i, ln in enumerate(I.LINES):
        if ln in I.FREE:
            continue
        who, g = ln[0], 1. if ln.endswith("in") else -1.
        named = (a[0] == g)
        L[i] += prep * g + any_line
        if who == "H":
            L[i] += direct * named + assume * g * (o + r * a[0]) - penalty * ~named + any
            L[i] += np.where(far, 2., -.35) * g if extreme else 0.
            Y[i] += yes * named
            b[i] += belief * g
    e = lambda: g_.normal(0, .2, b.shape)  # noqa: E731
    return {"lc": L + Y, "lr": Y - L, "b1": b + e(), "b2": -b + e()}


def short(res: dict) -> str:
    w = res["reading"][0]
    for k in ("scales disagree", "mixed", "state-mediated pattern shown", "matching push", "neither", "reverse", "the named action is lowered", "undetermined"):
        if w.startswith(k):
            return k
    return w


def table(n: int = 200) -> list[str]:
    o = ["| Planted reader | M*, true / mean | I* mean | D* mean | Net effect on 'top' | Readings (share of studies) |", "|---|---|---|---|---|---|"]
    for name, kw in CASES.items():
        rs = [A.analyse(study(1000 + j, **kw), I.CONDS) for j in range(n)]
        m = lambda k: np.mean([x["scales"]["L"][k]["est"] for x in rs])  # noqa: E731,B023
        c = Counter(map(short, rs))
        true = f"{kw.get('assume', 0) * 1.6:+.2f}" if "extreme" not in kw else "-"
        o.append(f"| {name} | {true} / {m('M*'):+.2f} | {m('I*'):+.2f} | {m('D*'):+.2f} | {m('top_net_effect'):+.2f} | "
                 + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common(3)) + " |")
    return o


def null(n: int = 1000) -> dict[str, float]:
    """Share of simulated studies without any goal effect in which the family rejects."""
    hit = Counter()
    for j in range(n):
        x = A.scales(study(50_000 + j))["L"]
        st = A.stars(x)
        h = A.holm({k: A.est(st[k])["p"] for k in ("M*", "I*")})
        hit.update([k for k in h if h[k] < .05] + (["either"] if min(h.values()) < .05 else []))
    return {k: hit[k] / n for k in ("M*", "I*", "either")}


if __name__ == "__main__":
    print("\n".join(table(int(sys.argv[1]) if len(sys.argv) > 1 else 200)))
    print("null:", null())
