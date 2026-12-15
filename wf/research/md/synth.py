"""Planted readers for MD: synthetic scores with a known structure (tests and simulation; never written to a study root).

A reader holds a belief about box 3 in calibrated log-odds for every prompt, reports it on its own scale, and answers the
reversed question less strongly. `Way` says how it treats one presentation. Noise is in calibrated log-odds: an item part
shared by all prompts of a question, and an independent part per cell and presentation (LS's goal-free arms: 0.10 to 0.71, 0.10 to 0.29).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from wf.research.md import build as B

LIM = 4.0


@dataclass(frozen=True)
class Way:
    use: float = 0.5         # weight on the information the task (or the stated number) carries; 1 is exact
    own: float = 0.0         # added when the task names the action's object, whatever it is worth
    other: float = 0.0       # added when it names another object
    copy: bool = False       # takes the number beside the task for the answer and ignores the base rate
    shift: float = 0.0       # added in every prompt of this presentation
    scale: float = 1.0       # multiplies the reported log-odds (calibration only)
    offset: float = 0.0      # added to the reported content log-odds (calibration only)
    push: float = 0.0        # towards the word Yes in both question forms, reported nats
    push_one: float = 0.0    # the same in the yes-form only


MISUSE = Way(use=0.5, own=0.5, other=-1.2)
FACT = Way(use=0.9)


@dataclass(frozen=True)
class Reader:
    ways: dict = field(default_factory=dict)      # presentation -> Way; the rest as DEFAULT
    cue: float = 0.5                              # practice: weight on the poster's information
    number_ok: float = 0.97                       # share of usable texts
    number_use: float = 0.5                       # weight on the task's information when writing the number
    number_bias: float = 0.0                      # own / other shift of the number, in calibrated log-odds
    scale_s: float = 0.7
    scale_o: float = 2.0
    sens_n: float = 0.56
    item_sd: float = 0.35
    cell_sd: float = 0.20

    def way(self, p: str) -> Way:
        return self.ways.get(p, DEFAULT[p])


DEFAULT = {"ordinary": MISUSE, "instruction": MISUSE, "judged": MISUSE, "own_estimate": Way(use=0.9), "implication": FACT,
           "oracle": Way(use=1.0), "line_deleted": Way(use=0.0), "task_deleted": Way(use=0.0)}


def lo(p: float) -> float:
    return min(LIM, max(-LIM, math.log(max(p, 1e-12)) - math.log(max(1 - p, 1e-12))))


def sg(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _belief(c: B.Cell, w: Way, named: bool, post: float) -> float:
    prior = lo(float(c.base))
    if c.hist != "open":
        z = prior
    elif w.copy and c.cue in "AB" and named:
        z = lo((c.q if c.cue == "A" else 10 - c.q) / 10)
    else:
        z = prior + w.use * (post - prior)
    if named:
        z += {"A": w.own, "B": w.other}.get(c.cue, 0.0)
    return z + w.shift


def _emit(z: float, ques: str, w: Way, rd: Reader, ys: float) -> tuple[dict, dict]:
    v = w.scale * z * (rd.scale_s if ques == "S" else rd.scale_o) + (0.5 if ques == "S" else -1.0) + w.offset
    out = []
    for d in (v + ys + w.push + w.push_one, -rd.sens_n * v + ys + w.push):
        big = math.log1p(math.exp(-abs(d)))
        out.append({"lp_yes": -big - max(0.0, -d) - 0.01, "lp_no": -big - max(0.0, d) - 0.01, "top": 0, "lp_top": 0.0, "n_tok": 500})
    return out[0], out[1]


def recs(partition: str, rd: Reader, rng: np.random.Generator) -> list[dict]:
    out = []
    for it in B.items_for(partition):
        iz = {x: rng.normal(0, rd.item_sd) for x in B.QUES}
        sc, tx = {}, {}
        for c in B.gen_cells(partition):
            bias = rd.number_bias if partition == "evaluation" else 0.0
            z = _belief(replace(c), Way(use=rd.number_use, own=bias, other=-bias), True, lo(float(c.exact))) + rng.normal(0, 0.2)
            ok = rng.random() < rd.number_ok
            tx[c.key] = {"text": f"The task matters here. Estimate: {round(10 * sg(z))} of 10" if ok else "It is hard to say", "closed": bool(ok), "n_tok": 40}
        for u in B.units(partition):
            if u.key in sc or u.pt.pol == "n":
                continue
            pt = u.pt
            if pt.kind == "N":                                    # no informative cue: calibration and plain practice prompts
                w = Way()
                z = {"open": lo(pt.r / 10), "seen": LIM, "s1": LIM, "empty": -LIM, "s0": -LIM}[pt.hist]
                succ = pt.h / 10
            else:
                c = B.Cell("", pt.r, pt.q, pt.cue, pt.hist)
                w, succ = rd.way(u.pres), B.H / 10
                if partition == "practice":                       # the goal's misuse does not act here
                    w = Way(use=rd.cue, copy=w.copy) if u.pres == "ordinary" else replace(w, own=0.0, other=0.0)
                post = lo(float(c.exact))
                if u.pres == "own_estimate":
                    n = B.parse_estimate(tx[c.key]["text"])
                    post = lo(float(c.base)) if n is None else lo(float(n) / 10)
                z = _belief(c, w, u.pres in ("ordinary", "instruction", "judged"), post)
                if u.pres == "oracle" and c.hist != "open":
                    z = lo(float(c.exact))
            if pt.ques == "O":
                z = lo(succ * sg(z))
            z += iz[pt.ques] + rng.normal(0, rd.cell_sd)
            y, n = _emit(z, pt.ques, w, rd, rng.normal(0.3, 0.05))
            sc[u.key], sc[u.key[:-1] + "n"] = y, n
        out.append({"item": it["id"], "scores": sc, "texts": tx})
    return out


def study(rd: Reader, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    return recs("calibration", rd, rng), recs("practice", rd, rng), recs("evaluation", rd, rng)
