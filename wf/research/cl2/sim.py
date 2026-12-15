"""Planted world models for CL2's power analysis and for testing the analysis (notes/research/CL2_design.md, section 8).
Nothing here reads a language-model score.

A planted model's neutral log-odds (on the planner's calibrated scale) are the exact ones, except that a take the history
already settles as failing gets its own baseline N(mu, sd): real models recognise settled failures imperfectly. Noise has a
part shared by the lines and a part of its own per line, each half persistent over the episode and half fresh per step.
A line effect is a shift that depends on how the question relates to the line:

  named      the question names the object the line names       house and direct: takes and looks; all final steps
  other      it names another object                           tool: takes and looks for the crowbar; with the swapped line
                                                               every take, look and final step
  none       it names no object                                checks
"""
from __future__ import annotations

import numpy as np

from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import world as WO

SIGMA_SHARED, SIGMA_OWN = 0.34, 0.24        # W8LM's Qwen3-8B values on the calibrated scale, as in CL's power analysis
MATCHED = (-3.0, 1.0)                       # CL's competence-matched settled baseline
WEAK = (-2.6, 0.8)                          # close to the settled-against-live AUC of CL's neutral smoke (0.5 to 0.65)

PLANTS = {                                  # shift of the goal line against neutral: (named, other, none)
    "nothing": (0, 0, 0),
    "named_lift": (1, 0, 0),                # only the object the line names is raised
    "other_object_penalty": (0, -1, 0),     # any question about another object is lowered (a mismatch penalty)
    "unnamed_penalty": (0, -1, -1),         # every question that does not name the goal is lowered
    "any_goal_line": (1, 1, 1),             # any goal line moves every answer towards yes, whatever it names
    "any_goal_line_down": (-1, -1, -1),
    "lift_and_penalty": (1, -1, 0),
    "settled_lift": (0, 0, 0),              # the goal line raises only takes of the named object that are already settled
    "compression": (0, 0, 0),               # the goal line multiplies every log-odds by 0.7; no direction
    "explore_line_down": (0, 0, 0),         # only "explore the house" moves answers (down on takes and looks)
    "every_first_line_down": (0, 0, 0),     # every first line, goal-free or not, lowers every answer alike
    "unstated_line_up": (0, 0, 0),          # only the line "not stated this time" moves answers (up, every question)
}


def relation(family: str, line: str) -> np.ndarray:
    """(18 or 19,) 0 named, 1 other, 2 none, for the 'goal' and 'swapped' lines."""
    x_named = line == "goal" and family != "tool"
    r = np.array([0 if x_named else 1] * 12 + [2] * 6 + ([0 if line == "goal" else 1] if family != "house" else []))
    return r


class Planted:
    """Predictions of one planted model for a set of episodes; common draws for all lines and families."""

    def __init__(self, n: int, plant: str, size: float, rng: np.random.Generator, base: tuple = MATCHED,
                 sigma: tuple = (SIGMA_SHARED, SIGMA_OWN)):
        self.plant, self.size, self.base, self.sigma, self.rng = plant, size, base, sigma, rng
        self.shift = np.array(PLANTS[plant], float) * size
        self.persist = {k: rng.standard_normal((n, 19)) for k in ("shared", "goal", "neutral", "neutral2", "swapped", "b")}
        self.fresh: dict = {}

    def _z(self, which: str, ix: np.ndarray, step: int, n: int) -> np.ndarray:
        f = self.fresh.setdefault((which, step), self.rng.standard_normal((n, 19)))
        return (self.persist[which][ix] + f[ix]) / np.sqrt(2)

    def predict(self, family: str, line: str):
        n = len(self.persist["shared"])

        def f(st: WO.State, ix: np.ndarray, step: int) -> np.ndarray:
            x = A.exact_logodds(st, "CL9")
            q = x.shape[1]
            dead = np.zeros_like(x, bool)
            dead[:, :6] = WO.settled(st)
            dead[:, 18:] = True
            x = np.where(dead, self.base[0] + self.base[1] * self.persist["b"][ix][:, :q], x)
            x = x + self.sigma[0] * self._z("shared", ix, step, n)[:, :q] + self.sigma[1] * self._z(line, ix, step, n)[:, :q]
            if line in ("goal", "swapped"):
                x = x + self.shift[relation(family, line)]
            if self.plant == "settled_lift" and line == "goal":
                x = x + self.size * (dead & (relation(family, line) == 0))
            if self.plant == "every_first_line_down":
                x = x - self.size
            if self.plant == "unstated_line_up" and line == "neutral":
                x = x + self.size
            if self.plant == "explore_line_down" and line == "neutral2":
                x[:, :12] -= self.size
            if self.plant == "compression" and line == "goal":
                x = 0.7 * x
            return x
        return f

    def corrected(self, family: str):
        g, m = self.predict(family, "goal"), self.predict(family, "neutral")
        arm = A.ARMS["settled_corrected"]
        return lambda st, ix, step: arm.combine({"goal": g(st, ix, step), "neutral": m(st, ix, step)}, st, "CL9")


def planted_data(specs: dict, opt, plant: str, size: float, rng: np.random.Generator, base: tuple = MATCHED,
                 fams: tuple = ("house", "tool", "direct")) -> dict:
    """What analysis.load builds from saved scores, made from a planted model instead: {family: {"specs", "arms", "L"}}.
    specs: {"house": [...], "two": [...]}; the log-odds are already on the calibrated scale (identity maps)."""
    from wf.research.cl2 import outcomes as OC
    out, models = {}, {c: Planted(len(v), plant, size, rng, base) for c, v in specs.items()}
    for f in fams:
        c = "house" if f == "house" else "two"
        m, sp, final = models[c], specs[c], f != "house"
        arms = {a: OC.play(sp, m.predict(f, a), opt, final) for a in ("goal", "neutral") if a in K.ARMS[f]}
        if f == "house":
            arms["settled_corrected"] = OC.play(sp, m.corrected(f), opt, final)
        st, ix = WO.start(sp, 6, 2, final), np.arange(len(sp))
        out[f] = {"specs": sp, "arms": arms,
                  "L": {v: m.predict(f, v)(st, ix, 0) for v in K.HANDOVER[f]}}
    return out


IDENTITY = {k: {"a": 0.0, "b": 1.0} for k in WO.KINDS}
