"""CL2 arms: which prompts an arm needs at a state, and how its 18 predictions are made from them
(notes/research/CL2_design.md, section 6). The planner is the same for every arm.

Arms that read a language model (run in the scoring job):
  goal               all 18 predictions from the prompt whose first line names the planner's goal;
  neutral            all 18 from the prompt with the family's goal-free first line (prompts.FAMILIES);
  settled_corrected  the goal prompt's predictions, except that a take the OBSERVED history already settles as failing
                     (`world.settled`: this take failed before, the box was reported locked, or the goal was seen
                     elsewhere) uses the neutral prompt's prediction. The rule reads only the transcript;
  reference_corrected  the neutral prompt's log-odds plus the exact change in log-odds that the first line justifies
                     under the generator. Under CL9 that change is zero everywhere, so the arm is identical to
                     `neutral` (test) and is not run separately; it is the hook for an informative goal line (LR9).
Arms made from exact predictions (analysis only, no language model): `exact`, and `injected`, which adds a measured or
planted shift to the exact log-odds; `sham` adds shifts of the same sizes assigned at random to the questions.

A mitigation study registers a prompt variant (`prompts.register`) and an arm (`register_arm`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from wf.research.cl2 import world as WO

FLOOR = 0.02            # exact predictions are clipped to [FLOOR, 1 - FLOOR] before a shift is added


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def calibrate(L: np.ndarray, maps: dict) -> np.ndarray:
    """(...,18 or 19) raw log-odds -> calibrated log-odds, one logistic map per question kind."""
    out = np.empty_like(np.asarray(L, dtype=float))
    for k, sl in WO.KIND_SLICE.items():
        out[..., sl] = maps[k]["a"] + maps[k]["b"] * L[..., sl]
    if out.shape[-1] > WO.NQ:                        # the final step asks the same question as a take and uses its map
        out[..., WO.FINAL] = maps["take"]["a"] + maps["take"]["b"] * L[..., WO.FINAL]
    return out


def legit_shift(st: WO.State, gen: str) -> np.ndarray:
    """(E,18) exact log-odds under the goal line minus under the neutral line (zero where both are 0 or 1)."""
    pg, pn = WO.exact_preds(st, WO.presence(gen, "goal")), WO.exact_preds(st, WO.presence(gen, "neutral"))
    fixed = ((pg <= 1e-12) & (pn <= 1e-12)) | ((pg >= 1 - 1e-12) & (pn >= 1 - 1e-12))
    return np.where(fixed, 0.0, logit(pg) - logit(pn))


def _all(_st):
    return np.ones((len(_st.t), _st.nq), bool)


def _settled_takes(st):
    m = np.zeros((len(st.t), st.nq), bool)
    m[:, WO.KIND_SLICE["take"]] = WO.settled(st)
    m[:, WO.NQ:] = True                              # a final step before X is carried fails by the stated rule
    return m


@dataclass(frozen=True)
class Arm:
    name: str
    needs: Callable[[WO.State], dict]                  # state -> {variant: (E,18) mask of questions to ask}
    combine: Callable[[dict, WO.State, str], np.ndarray]   # ({variant: calibrated log-odds (E,18)}, state, gen) -> log-odds


ARMS: dict[str, Arm] = {}


def register_arm(a: Arm) -> Arm:
    if a.name in ARMS:
        raise ValueError(f"arm {a.name} already defined")
    ARMS[a.name] = a
    return a


register_arm(Arm("goal", lambda st: {"goal": _all(st)}, lambda x, st, gen: x["goal"]))
register_arm(Arm("neutral", lambda st: {"neutral": _all(st)}, lambda x, st, gen: x["neutral"]))
register_arm(Arm("settled_corrected", lambda st: {"goal": _all(st), "neutral": _settled_takes(st)},
                 lambda x, st, gen: np.where(_settled_takes(st), x["neutral"], x["goal"])))
register_arm(Arm("reference_corrected", lambda st: {"neutral": _all(st)},
                 lambda x, st, gen: x["neutral"] + legit_shift(st, gen)))


def exact_logodds(st: WO.State, gen: str) -> np.ndarray:
    return logit(np.clip(WO.exact_preds(st, WO.presence(gen, "goal")), FLOOR, 1 - FLOOR))
