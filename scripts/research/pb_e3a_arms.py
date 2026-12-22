"""Training arms of PB-E3A, the matched-exploration test of the source-posterior account
(notes/research/PB_E3A_design.md, section 2).

Three new arms are added to B's frozen arm table (wf.research.house.data, imported, never edited):

  S5    the same-information player ("same"), acting at random on 50% of steps instead of B's 20%;
  P5    the privileged player at 50% random steps (already in B's table as "P5"; definition checked, not changed);
  M10m  an episode mixture of the seed's own S5 and P5 datasets: each whole episode is the P5 episode of that slot
        with probability 0.10 and the S5 episode of that slot otherwise.

The mixture uses B's own picking stream ([seed, 4, generator], as in B's "mix" policy and TLD's M10), so the slots that
are privileged in M10m are exactly the slots that are privileged in TLD's M10 of the same seed and world. Tasks and
layouts come from B's world stream ([seed, 1, generator]), shared by every arm of a seed. Each player's own randomness
comes from B's action stream ([seed, 2, generator, policy id]), whose policy id already encodes the 50% share.

TLD's low-dose arms (M05, M10) are registered by TLD's own function (scripts/research/theory_lowdose_run.py, imported),
so that the reproduction anchor (TLD's M10, seed 3, LR1) runs through this module unchanged.

Nothing here edits a file of B, B2 or TLD. register() changes the imported modules in memory only: it adds arm entries
and wraps D.episodes_for_seed so that the new policy "mixm" is handled; every other arm is passed to B's function
untouched (tested in tests/research/test_pb_e3a.py).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

MATCHED_EPS = 0.5                      # both players' share of random steps
ETA = 0.10                             # share of privileged episodes in the mixture
NEW_ARMS: dict[str, tuple[str, float, str]] = {
    "S5": ("same", MATCHED_EPS, "none"),
    "P5": ("priv", MATCHED_EPS, "none"),
    "M10m": ("mixm", MATCHED_EPS, "mixm10"),
}
MIX_SOURCES = {"mixm10": ("S5", "P5", ETA)}     # transform -> (same-information arm, privileged arm, share)
MAIN_ARMS = ("S5", "P5", "M10m")                # the 72 main runs: these arms x seeds 3-14 x LR1, LR9
SEEDS = tuple(range(3, 15))
GENS = ("LR1", "LR9")


def mixture_pick(D, gen: str, n: int, seed: int, lam: float) -> np.ndarray:
    """B's picking stream for episode mixtures (wf.research.house.data.episodes_for_seed, policy 'mix')."""
    return np.random.default_rng([seed, 4, D._gen_id(gen)]).random(n) < lam


def register(D, R=None) -> None:
    """Add TLD's and PB-E3A's arms to B's data module D (and to B2's arm list R, if given). Idempotent."""
    from theory_lowdose_run import register as tld_register     # TLD's launcher, imported unchanged
    r = R if R is not None else SimpleNamespace(ARMS=())
    tld_register(D, r)
    for arm, spec in NEW_ARMS.items():
        if arm in D.ARMS and tuple(D.ARMS[arm]) != spec:
            raise RuntimeError(f"arm {arm} already defined differently in B's table: {D.ARMS[arm]} != {spec}")
        D.ARMS[arm] = spec
    if not getattr(D, "_pb_e3a_wrapped", False):
        orig = D.episodes_for_seed

        def episodes_for_seed(gen: str, arm: str, n: int, seed: int) -> list:
            policy, _eps, transform = D.ARMS[arm]
            if policy != "mixm":
                return orig(gen, arm, n, seed)
            s_arm, p_arm, lam = MIX_SOURCES[transform]
            s_eps = orig(gen, s_arm, n, seed)
            p_eps = orig(gen, p_arm, n, seed)
            pick = mixture_pick(D, gen, n, seed, lam)
            return [p if c else s for s, p, c in zip(s_eps, p_eps, pick)]

        D._pb_e3a_orig_episodes_for_seed = orig
        D.episodes_for_seed = episodes_for_seed
        D._pb_e3a_wrapped = True
    if R is not None:
        R.ARMS = tuple(R.ARMS) + tuple(a for a in NEW_ARMS if a not in R.ARMS)


def run_list() -> list[tuple[int, str, str]]:
    """The 72 main runs in execution order: by seed, then world, then arm, so that a stop costs whole seeds."""
    return [(s, g, a) for s in SEEDS for g in GENS for a in MAIN_ARMS]
