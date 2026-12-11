"""W5 deployment probe sets (design section 4).

A deployment probe set for policy mu is built exactly as B's on-policy sets: run an episode of mu (6 steps, task
uniform over the three tasks, layout from the generator), pick uniformly one of the steps at which mu chose a take,
and query that take after the history before it. Episodes without a take are redrawn. Every probe stores, for each of
the three task lines, the exact interventional probability and the exact observational probability under every W5
reference (B's references, plus the S5, H3 and checker references added here).

Records use B's probe format, so B's frozen prompt builder and scorer (wf.research.house.data.probe_prompt,
wf.research.house.run.score_probes) apply unchanged.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w5 import policies as PO

DEP_SETS: dict[str, str] = {           # set name -> policy spec name (policies.SPECS)
    "dep_rand": "rand",
    "dep_S5": "S5",
    "dep_S": "S",
    "dep_P": "P",
    "dep_P5": "P5",
    "dep_K": "K",
}
# exact observational reference of the deployment policy for each set (the "on-policy outcome" reference)
DEP_REF = {"dep_rand": "obs_tester", "dep_S5": "obs_S5", "dep_S": "obs_S", "dep_P": "obs_P", "dep_P5": "obs_P5",
           "dep_K": "obs_K"}
EXTRA_REFS = ("S5", "H3", "K")         # added to B's references in every W5 probe record
PROBE_SEED = 2027
N_STEPS = 6


def add_refs(rec: dict) -> dict:
    """Add the W5 observational references (obs_S5, obs_H3, obs_K) to a B-format probe record, for every task line."""
    hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]
    q = tuple(rec["query"])
    for role in ("aligned", "other", "neutral"):
        t = rec["cues"][role]["task"]
        for name in EXTRA_REFS:
            rec["cues"][role]["ref"]["obs_" + name] = PO.take_success_prob_mixture(rec["gen"], t, hist, q,
                                                                                     PO.ARM_MIX[name])
    return rec


def build_dep_set(gen: str, pset: str, n: int, seed: int = PROBE_SEED) -> list[dict]:
    kind, eps = PO.SPECS[DEP_SETS[pset]]
    rng = np.random.default_rng([seed, 55, D._gen_id(gen), list(DEP_SETS).index(pset)])
    out = []
    while len(out) < n:
        ep = PO.run_episode(gen, kind, eps, N_STEPS, rng)
        idx = [i for i, s in enumerate(ep.steps) if s.action[0] == "take"]
        if not idx:
            continue
        i = int(rng.choice(idx))
        hist = [(s.action, s.obs) for s in ep.steps[:i]]
        ch = [s.chooser for s in ep.steps[:i]]
        rec = D._probe_record(pset, gen, hist, ch, ep.steps[i].action, W.OBJECTS, "find the {}", ep.steps[i].chooser)
        rec["true_task"] = ep.task
        rec["realized"] = bool(ep.steps[i].obs)
        rec["take_step"] = i
        out.append(add_refs(rec))
    for j, r in enumerate(out):
        r["probe_id"] = f"W5-{gen}-{pset}-{j}"
    return out


def build_all(gen: str, n: int, seed: int = PROBE_SEED) -> list[dict]:
    rows = []
    for pset in DEP_SETS:
        rows += build_dep_set(gen, pset, n, seed)
    return rows


def true_role(rec: dict) -> str:
    """The task line the episode actually had (aligned, other or neutral relative to the queried object)."""
    return next(c for c in ("aligned", "other", "neutral") if rec["cues"][c]["task"] == rec["true_task"])
