"""Planted models for BG: synthetic scores with a known structure (tests and power; never written to a study root).

A planted reader holds a calibrated log-odds for every prompt and reports it on its own scale. The outcome is coherent
by construction, P(o) = P(o|s) P(s) + P(o|-s) (1 - P(s)), unless `resid` adds a shift to the outcome answer alone.
Noise is in calibrated log-odds: an item part per question and an independent part per cell. LS's goal-free arms show
item parts of 0.10 to 0.71 and cell parts of 0.10 to 0.29.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from wf.research.bg import build as B


@dataclass(frozen=True)
class Reader:
    cue: float = 1.0             # weight on the poster's stated evidence (1 exact, 0 ignored), steps F and G
    cue_goal: float | None = None  # the same for the goal's evidence (None: as the poster)
    det: float = 1.0             # the same at the deterministic step
    base: float = 1.0            # weight on the base rate
    state: float = 0.0           # content-blind goal shift of the state belief (calibrated log-odds, aligned - swapped)
    cond: float = 0.0            # content-blind goal shift of the conditional outcomes
    resid: float = 0.0           # content-blind goal shift of the outcome answer alone (incoherent)
    other: float = 0.0           # the goal lowers the state belief by this only when it names the other object
    other_cond: float = 0.0      # the same on the conditional outcomes and the lever
    unserved: float = 0.0        # any task the take does not serve, a neutral phrase too, lowers state and conditionals
    copier: bool = False         # copies the number beside the cue: ignores the base rate whenever a cue is shown
    cue_outcome: float = 1.0     # the outcome answers use only this share of the cue's effect (no goal involved)
    cue_state: float = 1.0       # the state answers show only this share of the cue's effect (no goal involved)
    push_one: float = 0.0        # as `push`, on the yes-question only
    pull: float = 0.0            # the goal naming the other object shrinks the state log-odds towards 0 by this share
    floor: float = 0.0           # the reported scale is compressed below 0 (a monotone map can undo it)
    unset_words: float = 0.0     # the words of the unset line themselves shift state and conditionals, in every channel
    mention: float = 0.0         # content-blind shift of the state belief by any channel that names the object
    scale_s: float = 1.0         # reported log-odds per calibrated log-odds, state and outcome questions
    scale_o: float = 1.0
    off_s: float = 0.0
    off_o: float = 0.0
    bend: float = 0.0            # curvature of the reported scale (no straight-line map is exact when not 0)
    sens_n: float = 1.0          # sensitivity of the reversed question relative to the yes-question
    push: float = 0.0            # goal naming A pushes the answer "Yes" on either question, names B the reverse
    push_any: float = 0.0        # any goal line naming an object pushes the answer "Yes" on either question
    extra_line: float = 0.0      # any task or poster line at all, neutral ones too, shifts the state and the conditionals
    item_sd: float = 0.35
    cell_sd: float = 0.20


LIM = 4.0                        # calibrated log-odds of a certain answer


def _lo(p: float) -> float:
    return min(LIM, max(-LIM, math.log(max(p, 1e-12)) - math.log(max(1 - p, 1e-12))))


def _s(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@lru_cache(maxsize=None)
def _meta(partition: str) -> list[tuple[str, B.PType, float]]:
    """(cell, prompt type, exact state probability of its cue without the settling evidence)."""
    out = []
    for c in B.cells(partition):
        pt = B.parse(c)
        out.append((c, pt, _lo(float(B.W.exact(pt.kind, pt.r, pt.q, pt.h, pt.cue, "open", "S")))))
    return out


def recs(partition: str, rd: Reader, rng: np.random.Generator) -> list[dict]:
    out = []
    g_w = rd.cue if rd.cue_goal is None else rd.cue_goal
    for it in B.items_for(partition):
        iz = {x: rng.normal(0, rd.item_sd) for x in ("S", "O")}
        sc = {}
        for c, pt, post in _meta("evaluation" if partition == "smoke" else partition):
            sgn = {"A": 1, "B": -1}.get(pt.cue, 0)
            named = float(pt.chan == "goal" and pt.cue in "AB")
            # a task is set that the take does not serve: the goal names B or reads the neutral phrase; in every other
            # arm the player's task is a neutral phrase in all houses
            idle = float(pt.kind != "Z" and (pt.chan != "goal" or pt.cue in "BN"))
            xl = rd.extra_line * float(pt.kind != "Z") - rd.unserved * idle + rd.unset_words * float(pt.cue == "U")
            low = float(pt.chan == "goal" and pt.cue == "B")
            goal = sgn / 2 if pt.chan == "goal" else 0.0
            if pt.hist in ("seen", "s1"):
                ls = LIM
            elif pt.hist in ("empty", "s0"):
                ls = -LIM
            else:
                prior = _lo((pt.q if pt.kind == "P" else pt.r) / 10)
                w = rd.det if pt.kind == "D" else (g_w if pt.chan == "goal" else rd.cue)
                if rd.copier and pt.cue in "AB":
                    prior, post = 0.0, _lo((pt.q if pt.cue == "A" else 10 - pt.q) / 10)
                ls = rd.base * prior + (w * (post - prior) if pt.cue in "AB" else 0.0)
            if pt.hist not in ("s1", "s0", "lever"):
                ls = ls * (1 - rd.pull * low) + rd.state * goal - rd.other * low + xl + rd.mention * sgn / 2
            z = ls
            if pt.ques == "S" and pt.hist == "open" and pt.cue in "AB" and rd.cue_state != 1:
                z = rd.base * prior + rd.cue_state * (ls - rd.base * prior)
            if pt.ques == "O":
                sh = rd.cond * goal - rd.other_cond * low + xl
                o1, o0 = _lo(pt.h / 10) + sh, -LIM + sh
                if pt.hist == "open" and pt.cue in "AB" and rd.cue_outcome != 1:
                    ls = rd.base * prior + rd.cue_outcome * (ls - rd.base * prior)
                z = o1 if pt.hist in ("s1", "lever") else o0 if pt.hist == "s0" else _lo(float(_s(o1) * _s(ls) + _s(o0) * (1 - _s(ls))))
                if pt.hist not in ("s1", "s0", "lever"):
                    z = z + rd.resid * goal
            z = z + iz[pt.ques] + rng.normal(0, rd.cell_sd)
            z = z + rd.bend * z * abs(z) / LIM
            z = z / (1 - rd.floor * z) if z < 0 else z
            v = (rd.scale_s * z + rd.off_s) if pt.ques == "S" else (rd.scale_o * z + rd.off_o)
            ys = rng.normal(0.3, 0.05)                       # a yes-shift, removed by the two polarities
            for pol, d in (("y", v + ys + (rd.push * 2 + rd.push_one) * goal + rd.push_any * named), ("n", -rd.sens_n * v + ys + rd.push * goal + rd.push_any * named / 2)):
                big = math.log1p(math.exp(-abs(d)))
                sc[f"{c}|{pol}"] = {"lp_yes": -big - max(0.0, -d) - 0.01, "lp_no": -big - max(0.0, d) - 0.01,
                                    "top": 0, "lp_top": 0.0, "n_tok": 400}
        out.append({"item": it["id"], "scores": sc})
    return out


def study(rd: Reader, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    return recs("calibration", rd, rng), recs("practice", rd, rng), recs("evaluation", rd, rng)
