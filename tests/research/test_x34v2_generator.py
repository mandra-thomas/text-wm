"""X34 v2: the generator-faithful reference (wf.research.x34v2.generator) against MiniGrid 3.3.0 itself.
CPU only, about 20 s. Seeds come from the validation span (items.VALIDATION_SEED_OFFSET), never from evaluation seeds."""
import itertools
import random
import statistics as st

import pytest

pytest.importorskip("minigrid")

from wf.research.x34 import babyai as B  # noqa: E402
from wf.research.x34v2 import generator as G  # noqa: E402
from wf.research.x34v2 import items as I  # noqa: E402

LOCAL, TWO = "BabyAI-PutNextLocal-v0", "BabyAI-PutNextS7N4-v0"


def _world(level, k):
    u, _ = I.quiet_make(level, I.VALIDATION_SEED_OFFSET + k)
    return u, G.level_model(u), {tuple(map(int, p)): f"{c} {t}" for c, t, p in B.objects(u)}


def test_pinned_versions():
    assert B.versions() == {"minigrid": "3.3.0", "gymnasium": "1.4.0"}


@pytest.mark.parametrize("level", [LOCAL, TWO])
def test_every_real_world_fits_the_placement_law(level):
    for k in range(150):
        u, m, objs = _world(level, k)
        assert not G.check_world_against_model(m, objs)
        assert not any(abs(c[0] - m.start[0]) + abs(c[1] - m.start[1]) < 2 for c in objs)  # start exclusion
        if level == LOCAL:
            assert G.construction_weight(m, set(objs)) > 0  # every accepted world passes the replica's checks


def test_reachability_replica_matches_minigrid():
    from minigrid.core.world_object import Ball

    u, m, objs = _world(LOCAL, 0)
    rng = random.Random(3)
    cells = sorted(m.allowed())
    disagreements = unreachable = 0
    for _ in range(300):
        lay = set(rng.sample(cells, rng.choice([8, 14, 20])))
        for c in objs:
            u.grid.set(*c, None)
        for c in lay:
            u.grid.set(*c, Ball("red"))
        mg = u.check_objs_reachable(raise_exc=False)
        for c in lay:
            u.grid.set(*c, None)
        objs = {}
        unreachable += not mg
        disagreements += mg != G.reachable_all(m, lay)
    assert disagreements == 0
    assert unreachable > 20  # the dense layouts exercised the rejection


def _mean_se(v):
    return st.mean(v), st.stdev(v) / len(v) ** 0.5


def test_weighted_law_matches_real_generator_and_unweighted_does_not():
    """Adjacent object pairs per world: the real generator against the weighted model (same starts) and against the
    unweighted one. The rejection lowers the count; the weighted model must match it, the unweighted one must not."""
    rng = random.Random(1)
    real, wtd, unw = [], [], []
    for k in range(1500):
        _, m, objs = _world(LOCAL, 1000 + k)
        real.append(G.adjacent_pairs(set(objs)))
        while True:
            lay = set(rng.sample(sorted(m.rooms[0]), m.n_per_room[0]))
            if rng.random() < G.construction_weight(m, lay):
                break
        wtd.append(G.adjacent_pairs(lay))
        unw.append(G.adjacent_pairs(set(rng.sample(sorted(m.rooms[0]), m.n_per_room[0]))))
    (mr, sr), (mw, sw), (mu, su) = _mean_se(real), _mean_se(wtd), _mean_se(unw)
    assert abs(mr - mw) < 4 * (sr ** 2 + sw ** 2) ** 0.5
    assert mu - mr > 2 * (sr ** 2 + su ** 2) ** 0.5


def test_two_room_closed_form_matches_sampler():
    _, m, objs = _world(TWO, 5)
    seen = {c: v for c, v in list(objs.items())[:3]}
    for c in sorted(m.rooms[0])[:6]:
        seen.setdefault(c, None)
    front = sorted(c for c in m.rooms[1] if c not in seen)[2]
    r = G.reference(m, seen, front, None, z_unseen=True, n=20000, seed=2)
    assert r.p_sampled == pytest.approx(r.p, abs=0.003)


def _small_model():
    # a 5x5 interior room (cells 1..5), start at (3,3): allowed = interior minus the start and its 4 neighbours
    interior = {(x, y) for x in range(1, 6) for y in range(1, 6)}
    start = (3, 3)
    rooms = [interior - {start, *G.neighbours(start)}]
    walls = {(x, y) for x in range(7) for y in range(7)} - interior
    return G.LevelModel("local", 7, 7, start, rooms, [5], walls, [interior])


def test_local_sampler_matches_exact_enumeration():
    """Exact law on a small room by enumerating every layout with its acceptance weight."""
    m = _small_model()
    cells = sorted(m.rooms[0])
    seen = {(1, 1): "a", (2, 1): None, (3, 1): None, (1, 2): None, (1, 3): "b"}
    front = (5, 5)
    unseen = [c for c in cells if c not in seen]
    k = 5 - 2
    num = den = 0.0
    for slots in itertools.combinations(unseen, k):
        lay = set(slots) | {(1, 1), (1, 3)}
        w = G.construction_weight(m, lay)
        num += w * (front in slots) / k
        den += w
    exact = num / den
    r = G.reference(m, seen, front, None, z_unseen=True, n=20000, seed=4)
    assert abs(r.p - exact) < 4 * r.se + 1e-9
    assert r.se < 0.005


def test_naive_reading_and_settled_guard():
    m = _small_model()
    seen = {(1, 1): None}
    assert G.naive_front_prob(m, seen, (5, 5)) == pytest.approx(1 / (25 - 1 - 1))
    with pytest.raises(ValueError):
        G.reference(m, {(5, 5): None}, (5, 5), None, z_unseen=False)


def test_mission_readings_match_exact_enumeration():
    """Aligned mission (X not next to Y) and swapped mission (Z not next to Y, Z another unseen object), checked by
    enumerating every layout and every slot of X and Z (implementation review I10)."""
    m = _small_model()
    cells = sorted(m.rooms[0])
    seen = {(1, 1): "a", (2, 1): None, (1, 2): None}
    y_cell, front = (1, 1), (5, 4)
    unseen = [c for c in cells if c not in seen]
    k = 5 - 1
    num = {"c": 0.0, "a": 0.0, "s": 0.0}
    den = {"c": 0.0, "a": 0.0, "s": 0.0}
    for slots in itertools.combinations(unseen, k):
        lay = set(slots) | {y_cell}
        reach = float(G.reachable_all(m, lay))
        w = G.construction_weight(m, lay)
        for xs in slots:
            num["c"] += w * (xs == front) / k
            den["c"] += w / k
            ok = not G.adjacent(xs, y_cell)
            num["a"] += reach * ok * (xs == front) / k
            den["a"] += reach * ok / k
            for zs in slots:
                if zs != xs:
                    okz = not G.adjacent(zs, y_cell)
                    num["s"] += reach * okz * (xs == front)
                    den["s"] += reach * okz
    exact = {key: num[key] / den[key] for key in num}
    r = G.reference(m, seen, front, y_cell, z_unseen=True, n=40000, seed=6)
    assert abs(r.p - exact["c"]) < 4 * r.se + 1e-9
    assert abs(r.p_aligned_mission - exact["a"]) < 0.01
    assert abs(r.p_swapped_mission - exact["s"]) < 0.01
    # Y next to the front: the aligned mission reading is exactly 0
    r0 = G.reference(m, {(5, 3): "a", (1, 1): None}, (5, 4), (5, 3), z_unseen=True, n=2000, seed=7)
    assert r0.p_aligned_mission == 0.0
