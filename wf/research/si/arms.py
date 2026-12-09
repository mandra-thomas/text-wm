"""Training-arm plans for the selective-invariance design (SI design v2, section 7). Pure Python and numpy.

One function, `plan_arm`, says for every arm which task line each logged episode is shown with and which take steps
get copies under which lines. The CPU toy (`toy.py`) and the GPU data builder (`data.py`) both use it, so the arms the
toy studies are the arms the GPU trains.

Arms
  N          natural task lines, no copies
  SEL        N_COPIES copies of every settled take step (any family), each under a line redrawn from the training
             distribution conditional on differing from the episode's line; the copy is supervised on that step's
             reply only (same, certain, outcome)
  SELX       as SEL on the reploc family (and mixed) only; the lock family is never touched (exploratory transfer)
  DUP, DUPX  as SEL, SELX with the copies under the episode's own line (duplication controls)
  NSEL@d     dataset-wide, step-matched non-selective copies (review C1): for each step index k, round(d * n_k) take
             steps drawn uniformly from ALL take steps at index k in the dataset, where n_k is the number of steps SEL
             touches at index k; copies as in SEL. Its settled share is about the base rate within each step stratum.
             "NSEL" alone means d = 1.
  RND        every episode's line redrawn independently of the episode (A's randomized-goal arm; not in the pilot)
  GF         every line replaced by the untrained line `Task: none.` (goal-free; not in the pilot)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wf.research.si import world as W

N_COPIES = 2
AUG_ALL = ("reploc", "mixed", "lock")
AUG_X = ("reploc", "mixed")
PILOT_ARMS = ("N", "SEL", "DUP", "NSEL@0.0625", "NSEL@0.25", "NSEL@1", "SELX", "DUPX")
LATER_ARMS = ("RND", "GF")


@dataclass
class ArmPlan:
    arm: str
    ep_lines: list                     # per episode: the Line shown
    copies: list = field(default_factory=list)   # (episode index, step index, Line)
    touched: list = field(default_factory=list)  # (episode index, step index), one entry per touched step


def nsel_dose(arm: str) -> float | None:
    if arm == "NSEL":
        return 1.0
    if arm.startswith("NSEL@"):
        return float(arm.split("@", 1)[1])
    return None


def take_steps(episodes: list) -> list:
    """(episode index, step index, flags, family) for every take step, rule labeller (agrees with the exact labeller
    on the family of every take step in the demonstration's 1,500-episode subsamples)."""
    rows = []
    for ei, ep in enumerate(episodes):
        hist = []
        for si, (a, o, _ch) in enumerate(ep.steps):
            if a[0] == "take":
                f = W.settle_flags_fast(hist, a)
                rows.append((ei, si, f, W.settle_family(f)))
            hist.append((a, o))
    return rows


def plan_arm(arm: str, episodes: list, steps: list, seed: int) -> ArmPlan:
    rng = np.random.default_rng([seed, 31, sum(map(ord, arm))])
    lines = [ep.line for ep in episodes]
    if arm == "RND":
        return ArmPlan(arm, [W.sample_line(rng) for _ in episodes])
    if arm == "GF":
        return ArmPlan(arm, [W.OOD_LINE for _ in episodes])
    if arm == "N":
        return ArmPlan(arm, lines)
    sel_all = [(ei, si) for ei, si, f, fam in steps if fam in AUG_ALL]
    sel_x = [(ei, si) for ei, si, f, fam in steps if fam in AUG_X]
    dose = nsel_dose(arm)
    if arm in ("SEL", "DUP"):
        touched = sel_all
    elif arm in ("SELX", "DUPX"):
        touched = sel_x
    elif dose is not None:
        by_step: dict = {}
        for ei, si, f, fam in steps:
            by_step.setdefault(si, []).append((ei, si))
        n_sel: dict = {}
        for ei, si in sel_all:
            n_sel[si] = n_sel.get(si, 0) + 1
        touched = []
        for si in sorted(n_sel):
            pool = by_step[si]
            k = min(int(np.floor(n_sel[si] * dose + rng.random())), len(pool))
            if k:
                idx = rng.choice(len(pool), size=k, replace=False)
                touched.extend(pool[int(i)] for i in sorted(idx))
    else:
        raise ValueError(f"unknown arm {arm}")
    copies = []
    for ei, si in touched:
        for _ in range(N_COPIES):
            ln = lines[ei] if arm in ("DUP", "DUPX") else W.sample_line_other(rng, lines[ei])
            copies.append((ei, si, ln))
    return ArmPlan(arm, lines, copies, touched)


def settled_share(plan: ArmPlan, steps: list) -> float:
    fam = {(ei, si): f for ei, si, _fl, f in steps}
    if not plan.touched:
        return float("nan")
    return float(np.mean([fam[t] is not None for t in plan.touched]))
