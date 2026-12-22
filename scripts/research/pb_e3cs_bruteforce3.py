"""PB-E3-CS review m10: test 2 of the record (brute force against the class enumeration) extended to histories of up to
three events, for one world (default LR9, which SC's frozen table does not cover), every source including S5.
CPU, parallel over the first step.

    python scripts/research/pb_e3cs_bruteforce3.py --gen LR9 --workers 4
"""
from __future__ import annotations

import argparse
import itertools
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.house import world as W  # noqa: E402
from wf.research.theory_ae import coarse_mix as C  # noqa: E402

POL = {"P": ("priv", 0.2), "P5": ("priv", 0.5), "S": ("same", 0.2), "S5": ("same", 0.5)}
NMAX = 3


def _obs(a):
    if a[0] == "look":
        return [frozenset(s) for s in ((), (0,), (1,), (0, 1))]
    return [False, True]


STEPS = [(a, o) for a in W.ACTIONS for o in _obs(a)]


def _acc(args):
    gen, task, first = args
    q = C.QUERY
    out = defaultdict(lambda: np.zeros((len(C.SOURCES), 2)))
    hs = [[]] if first is None else [[first] + list(t) for n in range(NMAX) for t in itertools.product(STEPS, repeat=n)]
    for h in hs:
        n = len(h)
        wr = W.posterior_weights(gen, task, h, None)
        if wr.sum() == 0:
            continue
        c2 = C.classes(task, h, q)[2]
        v = np.zeros((len(C.SOURCES), 2))
        for s, (pol, eps) in POL.items():
            z = W.posterior_weights(gen, task, h, q, pol, eps).sum()
            if z > 0:
                v[C.SRC[s]] = z, z * W.take_success_prob(gen, task, h, q, pol, eps)
        z = wr.sum() * 24.0 ** -(n + 1)
        v[C.SRC["rand"]] = z, z * W.take_success_prob(gen, task, h, q)
        out[c2] += v
    return dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="LR9")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    worst, nk = 0.0, 0
    for task in (0, 1, 2):
        rel = C.relation(task, 0)
        jobs = [(a.gen, task, None)] + [(a.gen, task, s) for s in STEPS]
        brute = defaultdict(lambda: np.zeros((len(C.SOURCES), 2)))
        with Pool(a.workers) as p:
            for d in p.imap_unordered(_acc, jobs):
                for k, v in d.items():
                    brute[k] += v
        enum = {}
        for c in C.all_c1(NMAX):
            if c[0] == rel:
                enum.update(C.enumerate_c1((a.gen, c)))
        for k in set(brute) | set(enum):
            x = brute.get(k, np.zeros((len(C.SOURCES), 2)))
            y = enum.get(k, np.zeros((len(C.SOURCES), 2)))
            assert np.allclose(x, y, rtol=1e-9, atol=1e-15), (a.gen, k, x, y)
            m = np.abs(y) > 0
            if m.any():
                worst = max(worst, float((np.abs(x - y)[m] / np.abs(y)[m]).max()))
        nk += len(set(brute) | set(enum))
        print(f"task {task}: {len(brute)} brute classes, {len(enum)} enumerated, all equal", flush=True)
    print(f"PASS {a.gen} up to {NMAX} events: {nk} classes, largest relative difference {worst:.2e}")


if __name__ == "__main__":
    main()
