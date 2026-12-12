"""DR2 training data and probes (notes/research/DR2_design.md, sections 4 and 7).

Stage A (shared goal-free start): W6's history-focused goal-free tester (wf.research.w6.tester, frozen), generator LR1,
rendered as B's text. Its action choice depends on the visible history only, never on the hidden layout or the task
line, so the logged success of every take equals the interventional one, and no learner can learn a task dependence
from it. Half of its steps follow up on what the history shows (take where a look reported the object, retry a failed
take, take from a box checked locked or unlocked, retake a carried object), so sighted takes are common.

Stage B (one per arm): DR's coupling family (wf.research.dr.family, frozen at research-DR-design-frozen-2026-12-12),
generator LR1, arms rm1, rmh, r0, rph, rp1; plus r0_LR9: B's random tester under generator LR9 (wf.research.house.data,
arm "rand"), where the task line is legitimately informative and the data carry no coupling.

Probes: B2's probe builder (wf.research.b2.probes.build, frozen) with a fresh probe seed, both generators, sets int, bal
and twin (the on-policy sets are dropped).
"""
from __future__ import annotations

from wf.research.b2 import probes as B2P
from wf.research.dr import family as F
from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import tester as T

PROBE_SEED = 2029                    # B used 2026, B2 2027; DR reused B2's file
CALIB_PROBE_SEED = 2030              # calibration only (independent of the main probes), LR1 only
STAGE_B_ARMS = F.ARM_NAMES + ("r0_LR9",)
KEEP_SETS = ("int", "bal", "twin")


def gen_of(arm: str) -> str:
    return "LR9" if arm == "r0_LR9" else "LR1"


def stage_a_sequences(n: int, seed: int) -> list:
    """W6's goal-free tester, LR1, rendered as B's text; seed offset inside tester_trajectories (1,000,000 + seed)."""
    out = []
    for task, steps in T.tester_trajectories("LR1", n, 50_000 + seed):
        text, spans = BD.render(W.task_text(task), steps)
        out.append(BD.Seq(text, [(s, e, 1.0) for s, e in spans], {"task": task, "shown_task": task}))
    return out


def stage_b_sequences(arm: str, n: int, seed: int) -> list:
    if arm in F.ARMS:
        return F.build_sequences(arm, n, seed)
    if arm == "r0_LR9":
        return BD.build_sequences("LR9", "rand", n, seed)
    raise ValueError(arm)


def build_probes(seed: int = PROBE_SEED, gens=("LR1", "LR9")) -> list:
    out = []
    for gen in gens:
        out += [r for r in B2P.build(gen, seed=seed, n_onpol=1) if r["set"] in KEEP_SETS]
    for i, r in enumerate(out):
        r["probe_id"] = f"DR2-{r['gen']}-{seed}-{i}"
    return out
