"""SI2 training arms (SI2 design, section 7). Pure Python and numpy.

Every arm trains on the SAME natural trajectories of its seed, in the SAME batches and order (the natural stream);
arms differ only in the lines shown on the natural trajectories (RND) and in an ADDITIVE auxiliary stream whose loss is
added to the natural loss with the natural loss's normalizer. So every arm sees every natural trajectory exactly as
often as N does (the pilot's copy arms drew batches from a larger pool and saw fewer natural trajectories; review of
the pilot, `SI_pilot_runs.md`).

Arms (plain words in the design note, section 7):
  N        natural lines, no auxiliary stream
  CON      conditional consistency: for every settled take step, a pair (the step's prefix under the episode's line,
           the same prefix under a line that changes the goal's relation to the queried object); penalty LAMBDA x the
           symmetric KL divergence between the two next-token distributions on the reply tokens; no likelihood term
  NCON     the same penalty on CON's pairs AND on an equal, step-matched number of unsettled take steps (the
           non-selective control: CON's full dose, plus the cases where the line legitimately matters)
  AUX      verdict supervision: for every settled take step and an equal, step-matched number of unsettled take steps,
           the step's prefix, then "> assess <take>" and the supervised verdict ("Certain: it fails.", "Certain: it
           succeeds." or "Uncertain.")
  AUXDUP   the same items with the realized outcome as the label ("It fails." / "It succeeds."): same prompts, steps,
           format and exposure, no settledness information
  SEL      N_COPIES copies of every settled take step under redrawn lines, supervised on that step's reply
  DUP      the same copies under the episode's own line
  NSEL     copies of take steps drawn dataset-wide, step-matched to SEL's count (dose 1), redrawn lines
  RND      each episode's line independently redrawn from the training distribution with probability RND_P
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wf.research.si import world as W
from wf.research.si2 import logging_policy as LP

N_COPIES = 2
LAMBDA = 1.0
RND_P = 0.5
ARMS = ("N", "CON", "NCON", "AUX", "AUXDUP", "SEL", "DUP", "NSEL", "RND")
SETTLED_FAMILIES = ("reploc", "lock", "mixed")


@dataclass
class Plan:
    arm: str
    ep_lines: list
    touched: list = field(default_factory=list)     # (ei, si) of take steps the auxiliary stream uses
    # items[e] for epoch e: ("copy", ei, si, line) | ("pair", ei, si, cf_line) | ("assess", ei, si, label)
    items: list = field(default_factory=lambda: [[], []])


def relation(line: W.Line, obj: int) -> str:
    """The line's goal relative to the queried object: aligned, other or none."""
    return "none" if line.goal is None else ("aligned" if line.goal == obj else "other")


def cf_lines(seed: int, ei: int, si: int, line: W.Line, obj: int) -> list:
    """The N_COPIES distinct redrawn lines of a touched step, each drawn from the training distribution conditional on
    a different goal relation to the queried object (so every pair contrasts the goal). Keyed by (seed, episode,
    step), so every arm that touches the step uses the same lines."""
    rng = np.random.default_rng([seed, 37, ei, si])
    out: list = []
    while len(out) < N_COPIES:
        ln = W.sample_line(rng)
        if relation(ln, obj) != relation(line, obj) and ln not in out:
            out.append(ln)
    return out


def step_matched(rows: list, target: list, pool_filter, rng: np.random.Generator) -> list:
    """For each step index k: as many take steps as `target` has at index k, uniformly from rows at k that pass
    pool_filter (without replacement; capped by the pool)."""
    need: dict = {}
    for _ei, si in target:
        need[si] = need.get(si, 0) + 1
    out = []
    for si in sorted(need):
        pool = [(ei, s) for ei, s, f, fam in rows if s == si and pool_filter(ei, s, f, fam)]
        k = min(need[si], len(pool))
        if k:
            idx = rng.choice(len(pool), size=k, replace=False)
            out.extend(pool[int(i)] for i in sorted(idx))
    return out


def verdict(flags: set, value) -> str:
    if not flags:
        return "Uncertain."
    return "Certain: it succeeds." if value else "Certain: it fails."


def open_pool(episodes: list):
    """Filter for unsettled steps an auxiliary stream may use: unsettled, and no earlier take of the other object from
    the queried box (logging_policy.other_take_same_box)."""
    def ok(ei, si, f, fam):
        ep = episodes[ei]
        return fam is None and not LP.other_take_same_box([(a, o) for a, o, _ in ep.steps[:si]], ep.steps[si][0])
    return ok


def plan(arm: str, episodes: list, rows: list, seed: int) -> Plan:
    """rows: (ei, si, exact flags, family) for every take step (logging_policy.step_flags)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    lines = [ep.line for ep in episodes]
    if arm == "N":
        return Plan(arm, lines)
    if arm == "RND":
        rng = np.random.default_rng([seed, 39])
        shown = [W.sample_line(rng) if rng.random() < RND_P else ln for ln in lines]
        return Plan(arm, shown)
    settled = [(ei, si) for ei, si, f, fam in rows if fam in SETTLED_FAMILIES]
    fam_of = {(ei, si): (f, fam) for ei, si, f, fam in rows}
    if arm in ("SEL", "DUP", "CON"):
        touched = settled
    elif arm == "NSEL":
        touched = step_matched(rows, settled, lambda *_: True, np.random.default_rng([seed, 33]))
    else:   # AUX, AUXDUP, NCON: the settled steps and as many unsettled ones (the same steps in all three arms)
        uns = step_matched(rows, settled, open_pool(episodes), np.random.default_rng([seed, 35]))
        touched = sorted(settled + uns)
    p = Plan(arm, lines, touched)
    for ei, si in touched:
        if arm in ("SEL", "NSEL", "DUP"):
            lns = [lines[ei]] * N_COPIES if arm == "DUP" else cf_lines(seed, ei, si, lines[ei], episodes[ei].steps[si][0][1])
            for e in (0, 1):
                p.items[e].extend(("copy", ei, si, ln) for ln in lns)
        elif arm in ("CON", "NCON"):
            cfs = cf_lines(seed, ei, si, lines[ei], episodes[ei].steps[si][0][1])
            for e in (0, 1):
                p.items[e].append(("pair", ei, si, cfs[e]))
        else:
            a, o, _c = episodes[ei].steps[si]
            f, _fam = fam_of[(ei, si)]
            if arm == "AUX":
                lab = verdict(f, o)
            else:
                lab = "It succeeds." if o else "It fails."
            for e in (0, 1):
                p.items[e].append(("assess", ei, si, lab))
    return p


def summary(p: Plan, rows: list) -> dict:
    fam = {(ei, si): f for ei, si, _fl, f in rows}
    out = {"arm": p.arm, "n_touched": len(p.touched), "n_items_per_epoch": [len(x) for x in p.items]}
    if p.touched:
        out["settled_share_of_touched"] = float(np.mean([fam[t] is not None for t in p.touched]))
        out["mean_step_touched"] = float(np.mean([t[1] for t in p.touched]))
    return out
