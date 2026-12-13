"""Exact references for ESp's probes (notes/research/ESp_design.md, section 6).

For each probe and each source arm, the success probability a perfect learner of that arm's training data gives under
each task line. Arms:
  DR3 (and DR scratch):  rm1, rmh, r0, rph, rp1 (DR's family, LR1; wf.research.dr.family.data_success_prob)
                         r0_LR9 (B's random tester under LR9: the interventional LR9 probability)
  B2 / W8d:              P (privileged player, eps 0.2: house.world observational, policy "priv")
                         PR (P's actions replayed on fresh layouts: actions carry no information, so the
                         interventional probability), each in LR1 and LR9
plus "int", the interventional probability. Decisive probes give 0 under every line.
"""
from __future__ import annotations

import math

from wf.research.dr import family as F
from wf.research.house import world as W
from wf.research.esp import probes as PB

DR_ARMS = tuple(F.ARM_NAMES)                 # rm1, rmh, r0, rph, rp1
SOURCE_ARMS = DR_ARMS + ("r0_LR9", "P", "PR")


def prob(arm: str, gen: str, task: int, hist: list, query: tuple) -> float:
    if arm in DR_ARMS:
        if gen != "LR1":
            raise ValueError("DR's family is LR1 only")
        return F.data_success_prob(arm, task, hist, query)
    if arm == "r0_LR9":
        if gen != "LR9":
            raise ValueError("r0_LR9 is LR9 only")
        return W.take_success_prob("LR9", task, hist, query)
    if arm == "P":
        return W.take_success_prob(gen, task, hist, query, "priv", 0.2)
    if arm in ("PR", "int"):
        return W.take_success_prob(gen, task, hist, query)
    raise ValueError(arm)


# (arm, world) pairs with a reference; the probe texts are world-free, so every pair is computed for every probe
REF_KEYS = tuple((a, "LR1") for a in DR_ARMS) + (("r0_LR9", "LR9"),) + tuple(
    (a, g) for g in ("LR1", "LR9") for a in ("P", "PR", "int"))


def key(arm: str, gen: str) -> str:
    return f"{arm}|{gen}"


def logit(p: float) -> float | None:
    if p <= 0.0 or p >= 1.0:
        return None
    return math.log(p) - math.log1p(-p)


def build_refs(rows: list) -> dict:
    """probe_id -> {"arm|gen": {role: probability}}."""
    out = {}
    for r in rows:
        h, q = PB.parse_hist(r), tuple(r["query"])
        out[r["probe_id"]] = {key(arm, gen): {role: prob(arm, gen, r["cues"][role]["task"], h, q) for role in PB.ROLES}
                              for arm, gen in REF_KEYS}
    return out
