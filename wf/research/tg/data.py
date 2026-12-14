"""TG's data source for DR3's runner (wf.research.dr3.run). DR3's runner reads its data through a module it calls DD
(wf.research.dr2.data, frozen); tg.run replaces that module reference with this one, which serves TG's new arms from
wf.research.tg.family and delegates every other arm to DR2's data module unchanged. Nothing in DR3's runner changes."""
from __future__ import annotations

from wf.research.dr2 import data as DD
from wf.research.tg import family as T

STAGE_B_ARMS = tuple(DD.STAGE_B_ARMS) + tuple(T.NEW_ARMS)
stage_a_sequences = DD.stage_a_sequences
build_probes = DD.build_probes


def gen_of(arm: str) -> str:
    if arm in T.NEW_ARMS:
        return T.NEW_ARMS[arm]["gen"]
    return DD.gen_of(arm)


def stage_b_sequences(arm: str, n: int, seed: int) -> list:
    if arm in T.NEW_ARMS:
        return T.build_sequences(arm, n, seed)
    return DD.stage_b_sequences(arm, n, seed)
