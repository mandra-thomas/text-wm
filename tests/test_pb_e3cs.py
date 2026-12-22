"""Tests for PB-E3-CS (notes/research/PB_E3CS_record.md, section 1), fixed before any pattern was computed."""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.theory_ae import coarse_mix as C
from wf.research.theory_ae import mixture_arms as MA

ROOT = Path(__file__).resolve().parents[1]
POL = {"P": ("priv", 0.2), "P5": ("priv", 0.5), "S": ("same", 0.2), "S5": ("same", 0.5)}


def _tup(x):
    return tuple(_tup(v) for v in x) if isinstance(x, list) else x


def test_lr1_equals_sc_frozen_table_up_to_two_events():
    fx = json.load(open(ROOT / "tests/data/pb_e3cs_sc_tables_le2.json"))
    assert fx["sha256"].startswith("789bb78b")
    sc = {(r[0], _tup(r[1])): r[2] for r in fx["rows"]}
    mine = {}
    for c in C.all_c1(2):
        mine.update(C.enumerate_c1(("LR1", c)))
    assert set(mine) == set(sc)
    for k, v in sc.items():
        for s, (z, q) in v.items():
            assert mine[k][C.SRC[s], 0] == pytest.approx(z, rel=1e-9, abs=1e-300)
            assert mine[k][C.SRC[s], 1] == pytest.approx(q, rel=1e-9, abs=1e-300)


def _obs(a):
    if a[0] == "look":
        return [frozenset(s) for s in ((), (0,), (1,), (0, 1))]
    return [False, True]


@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_brute_force_all_histories_up_to_two_events(gen):
    steps = [(a, o) for a in W.ACTIONS for o in _obs(a)]
    q = C.QUERY
    for task in (0, 1, 2):
        rel = C.relation(task, 0)
        brute = defaultdict(lambda: np.zeros((len(C.SOURCES), 2)))
        for n in range(3):
            for h in itertools.product(steps, repeat=n):
                h = list(h)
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
                brute[c2] += v
        enum = {}
        for c in C.all_c1(2):
            if c[0] == rel:
                enum.update(C.enumerate_c1((gen, c)))
        for k in set(brute) | set(enum):
            a = brute.get(k, np.zeros((len(C.SOURCES), 2)))
            b = enum.get(k, np.zeros((len(C.SOURCES), 2)))
            assert np.allclose(a, b, rtol=1e-9, atol=1e-15), (gen, k, a, b)


@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_raw_equals_the_frozen_world(gen):
    rng = np.random.default_rng(5)
    for _ in range(80):
        L = int(rng.integers(0, 6))
        ep = W.run_episode(gen, "tester", 1.0, L, rng)
        t, h = int(rng.integers(0, 3)), [(s.action, s.obs) for s in ep.steps]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        z = C.raw(gen, t, h, q)
        for nm, (pol, eps) in list(POL.items()) + [("rand", (None, 0.0))]:
            w = W.posterior_weights(gen, t, h, q if pol else None, pol, eps)
            f = 1.0 if pol else 24.0 ** -(len(h) + 1)
            assert z[C.SRC[nm], 0] == pytest.approx(w.sum() * f, rel=1e-9)
            if w.sum() > 0:
                assert z[C.SRC[nm], 1] / z[C.SRC[nm], 0] == pytest.approx(
                    W.take_success_prob(gen, t, h, q, pol, eps), abs=1e-9)


@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_empty_history_coarse_equals_exact(gen):
    for rel, task in (("A", 0), ("O", 1)):
        zs = sum(C.enumerate_c1((gen, (rel, ()))).values())
        for comps_c, comps_e in (([(0.1, "P"), (0.9, "S")], MA.episode_mix(0.1)),
                                 ([(0.1, "P5"), (0.9, "S5")], MA.episode_mix(0.1, priv=POL["P5"], same=POL["S5"]))):
            assert C.mix_p(zs, comps_c) == pytest.approx(MA.success_prob(gen, task, [], C.QUERY, comps_e, "episode"), abs=1e-12)
