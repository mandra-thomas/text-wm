"""Training data of W6d (notes/research/W6d_design.md, section 3). W6c's copies (wf.research.w6c.data, frozen), changed
in two ways:

1. No exclusion by history: play copies identical to a probe's history are made (W6c dropped them, which left every
   one-step history untaught). Probes are held out by seed instead: they are B's fixed probe file, drawn from streams
   no training data use.
2. Probe-kind copies: N_TESTER per seed, built as B built its settled-retry probes. A random-tester history of 0 to 5
   steps (length uniform) in a fresh house of the play's generator, containing at least one failed take of an object not
   yet carried, then that take repeated (retry: fails) or, for the look arm, a look into a random box with the house's
   reply. The task line is drawn uniformly from the three and is independent of the house. P and PR of a seed get the
   same probe-kind copies.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import data as D
from wf.research.w6c import data as DC

N_TESTER = 10_000
ADDS, PLAYS = DC.ADDS, DC.PLAYS


def tester_copies(add: str, gen: str, n: int, seed: int) -> list[tuple[int, list]]:
    if add == "none":
        return []
    rng = np.random.default_rng([4_000_000 + seed, BD._gen_id(gen)])
    out = []
    while len(out) < n:
        task = int(rng.integers(0, 3))
        length = int(rng.integers(1, 6))
        lay = W.sample_layout(gen, task, rng)
        ep = W.run_episode(gen, "tester", 1.0, length, rng, task=task, layout=lay)
        steps = [(s.action, s.obs) for s in ep.steps]
        carried, failed = set(), []
        for a, o in steps:
            if a[0] == "take" and not o and a[1] not in carried:
                failed.append(a)
            if a[0] == "take" and o:
                carried.add(a[1])
        failed = [a for a in failed if a[1] not in carried]
        if not failed:
            continue
        q = failed[int(rng.integers(0, len(failed)))]
        if add == "retry":
            last = (q, False)
        else:
            know = W.Know()
            for a, o in steps:
                know.update(a, o)
            act = ("look", int(rng.integers(1, W.K + 1)))
            last = (act, W.step(lay, know.carried, act, rng))
        out.append((task, steps + [last]))
    return out


def encode(gen: str, arm: str, n: int, seed: int) -> list[tuple[list[int], list[float]]]:
    """Play episodes, W6c's play copies with no exclusion by history, and the probe-kind copies; a copy is supervised
    on its last reply only."""
    play, add = arm.split("+")
    DC.FORBIDDEN.clear()
    m = DC.matched_sites(gen, n, seed)
    out = [D.sym_encode(t, s) for t, s, _ in m["eps"][play]]
    k = N_TESTER if n >= 5000 else max(1, n // 2)          # validation sets (1,000 episodes) get proportionally fewer
    for task, steps in DC.copies(add, m["eps"][play], m["chosen"][play], seed, gen) + tester_copies(add, gen, k, seed):
        ids, mask = D.sym_encode(task, steps)
        out.append((ids, [0.0] * (len(mask) - 1) + [1.0]))
    return out
