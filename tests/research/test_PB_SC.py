"""PB_SC: the enumeration, the planted learners, the planner arrays and the runner's data (no training)."""
import json
import math

import numpy as np
import pytest

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.pb_sc import cells as Z
from wf.research.pb_sc import coarse as K
from wf.research.pb_sc import learners as Q
from wf.research.pb_sc import run as R
from wf.research.pb_sc import tables as T
from wf.research.w6 import data as D


@pytest.fixture(scope="module")
def tab(tmp_path_factory):
    import pickle
    p = tmp_path_factory.mktemp("t") / "t.pkl"
    out = {}
    for c in T.all_c1(3):
        out.update(K.enumerate_c1(c))
    pickle.dump({"sources": K.SOURCES, "c2": out}, open(p, "wb"))
    return Q.Tables(p)


def _histories(n, length, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        L = int(rng.integers(0, length + 1))
        ep = W.run_episode("LR1", "tester", 1.0, L, rng)
        yield int(rng.integers(0, 3)), [(s.action, s.obs) for s in ep.steps], \
            ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))


def test_raw_equals_the_frozen_world():
    for t, h, q in _histories(80, 5):
        z = K.raw(t, h, q)
        for nm, pol, eps in (("P", "priv", 0.2), ("P5", "priv", 0.5), ("S", "same", 0.2), ("rand", None, 0.0)):
            w = W.posterior_weights("LR1", t, h, q if pol else None, pol, eps)
            f = 1.0 if pol else 24.0 ** -(len(h) + 1)
            assert z[K.SRC[nm], 0] == pytest.approx(w.sum() * f, rel=1e-9)
            assert z[K.SRC[nm], 1] / z[K.SRC[nm], 0] == pytest.approx(W.take_success_prob("LR1", t, h, q, pol, eps), abs=1e-9)
        # replays and the goal-free tester carry no information about the house
        pi = W.take_success_prob("LR1", t, h, q)
        for nm in ("PR", "PR5", "hist"):
            assert z[K.SRC[nm], 1] / z[K.SRC[nm], 0] == pytest.approx(pi, abs=1e-9)


def test_total_probability_by_length(tab):
    """Over all histories of length t, the logged takes of one query sum to the policy's frequency of that take at step
    t; over all 12 queries of a random tester that is 1/2."""
    for L in range(4):
        z = sum(a[K.SRC["rand"], 0] for (r, e), a in tab.c2.items() if r == "N" and len(e) == L)
        assert 12 * z == pytest.approx(0.5, abs=1e-9)


def test_enumeration_matches_simulation(tab):
    for s in K.SOURCES:
        n, cnt, ok = 6000, {}, {}
        for task, steps in R.source_episodes(s, n, 4242):
            for i, (a, o) in enumerate(steps[:4]):
                if a[0] == "take":
                    c = K.classes(task, steps[:i], a)[1]
                    cnt[c] = cnt.get(c, 0) + 1; ok[c] = ok.get(c, 0) + int(o)
        big = [c for c in cnt if cnt[c] >= 150]
        assert len(big) >= 4
        for c in big:
            z, q = tab.c1[c][K.SRC[s]]
            assert abs(cnt[c] - 4 * n * z) < 5 * math.sqrt(4 * n * z) + 1
            assert abs(ok[c] / cnt[c] - q / z) < 5 * math.sqrt(max(q / z * (1 - q / z), 1e-3) / cnt[c])


def test_box_blind_state_hides_which_take_failed():
    h = [(("take", 0, 3), False)]
    retry, twin = K.classes(0, h, ("take", 0, 3)), K.classes(0, h, ("take", 0, 4))
    assert retry[1] == twin[1] and retry[2] != twin[2]


def test_learners_reduce_to_their_limits(tab):
    rows = list(_histories(60, 3, 1))
    it = Q.Items(tab, rows)
    mix = {"P": 1.0}
    assert np.allclose(Q.model_a(it, mix, 10 ** 12, 0.1), it.p("2", mix), atol=1e-5)
    assert np.allclose(Q.model_a(it, mix, 20000, 1e15), it.interventional(), atol=1e-6)
    assert np.allclose(Q.model_c(it, tab, mix, 1e9, 7.5), it.p("2", mix), atol=1e-9)
    assert np.allclose(Q.model_c(it, tab, mix, 0.0, 7.5), it.p("0", mix), atol=1e-12)
    e = it.length == 0                                     # Proposition 2: nothing to lose on the empty history
    assert np.allclose(it.p("1", mix)[e], it.p("h", mix)[e], atol=1e-12)
    g = tab.gains(mix)
    assert g[0] > 0 and g[1] > 0


def test_mixture_is_the_source_posterior_mixture(tab):
    it = Q.Items(tab, list(_histories(40, 3, 2)))
    m, q = {"P": 0.1, "S": 0.9}, 0.1
    for lv in "012h":
        z = {"0": it.z0, "1": it.z1, "2": it.z2, "h": it.zr}[lv]
        zp, zs = z[:, K.SRC["P"], 0], z[:, K.SRC["S"], 0]
        w = q * zp / (q * zp + (1 - q) * zs)
        assert np.allclose(it.p(lv, m), w * it.p(lv, {"P": 1.0}) + (1 - w) * it.p(lv, {"S": 1.0}))


def test_lr_time_is_the_schedule():
    t = 2000
    s = np.arange(t); warm = 60
    assert Q.lr_time(t, t) == pytest.approx(np.sum(np.minimum(1, (s + 1) / warm) * .5 * (1 + np.cos(np.pi * s / t))))
    assert Q.lr_time(500, t) < Q.lr_time(t, t)


def test_cells_and_datasets():
    rs = Z.runs()
    assert len({r["id"] for r in rs}) == len(rs)
    a, b = R.assignment({"P": 0.05, "S": 0.95}, 20000, 700), R.assignment({"PR": 0.05, "S": 0.95}, 20000, 700)
    assert len(a["P"]) == 1000 and np.array_equal(a["P"], b["PR"])
    assert sorted(np.r_[a["P"], a["S"]]) == list(range(20000))
    for s in ("P", "PR", "S", "hist"):
        assert (R.dataset({s: 1.0}, 200, 703) == R.encode(D.trajectories("LR1", s, 200, 703))).all()
    # a replay keeps every action and the task
    x, y = R.dataset({"P5": 1.0}, 200, 703), R.dataset({"PR5": 1.0}, 200, 703)
    assert (x[:, 1] == y[:, 1]).all() and (x[:, 2::2] == y[:, 2::2]).all() and (x != y).any()
    u, v = R.dataset({"P": 0.5, "S": 0.5}, 200, 703), R.dataset({"PR": 0.5, "S": 0.5}, 200, 703)
    assert (u[:, 1:3] == v[:, 1:3]).all()


def test_planner_arrays_equal_the_frozen_planners():
    from wf.research.dr3p import episodes as E
    from wf.research.dr3p import policy as Y
    from wf.research.pb_sc import plan as P
    from wf.research.w8c import core as C
    rec = P.build_episodes(990_002, 3)
    pl, par = P.Plan(rec), E.params("LR1")
    specs = [s for _, s in E.specs_of(rec)]

    class Noisy:
        role, name = "aligned", "noisy"

        def dists(self, keys):
            out = []
            for k in keys:
                n = len(C.outcomes(k[2]))
                d = C.obs_dist_or_none("LR1", k[0], k[1], k[2], ("B", "priv", 0.2))
                d = np.full(n, 1 / n) if d is None else d
                d = (d + 1e-3) * np.exp(0.7 * np.array([C._key_noise(i, k) for i in range(n)]))
                out.append(d / d.sum())
            return out
    pr = C.Cached(Noisy())
    root = np.array([pr.get([k])[0][0] for k in pl.root_rows]).reshape(-1, 6)
    info = pl.pad([pr.get([k])[0] for k in pl.info_rows])
    ch = np.zeros(len(pl.child_rows))
    for i in pl.child_idx:
        ch[i] = pr.get([pl.child_rows[i]])[0][0]
    ch = ch.reshape(-1, 12, 4, 6)
    for nm, f in (("voi", pl.voi), ("thr", pl.thr)):
        first, box = f(root, info, ch)
        ref = Y.episode_values(pr, specs, par, nm)
        assert np.allclose(pl.value(first, box), [v for v, _ in ref], atol=1e-12)
        assert [("take", pl.goal[i], k + 1) if k < 6 else P.INFO[k - 6] for i, k in enumerate(first)] == [a for _, a in ref]
    assert pl.evaluate(pl.pi_root, pl.pi_child)["voi"]["regret"] == pytest.approx(0, abs=1e-12)


def test_scoring_matches_w6_and_training_matches_w6(tmp_path):
    torch = pytest.importorskip("torch")
    from wf.research.w6 import run as W6R
    torch.set_num_threads(1)
    ev = tmp_path / "eval"; ev.mkdir()
    pr = [r for r in BD.build_probes("LR1", 5, 40, 2) if r["set"] == "int"]
    (ev / "probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pr))
    n = 256
    # W6's own loop
    cfg = {"seed": 703, "config": "ref", "rendering": "sym", "init_from": None, "gen": "LR1", "arm": "P", "n_train": n,
           "n_val": 8, "steps": 6, "bs": 128, "lr": 1e-3, "curve": False, "save_model": True}
    d = tmp_path / "w6"; d.mkdir()
    W6R.train_and_score(cfg, d, pr)
    ref = {k: v.float() for k, v in torch.load(d / "model_final.pt").items()}
    torch.manual_seed(703)
    m = R.new_model("ref")
    R.train(m, R.dataset({"P": 1.0}, n, 703), 6, 1e-3, 703)
    for k, v in m.state_dict().items():
        assert torch.allclose(v.half().float(), ref[k], atol=1e-4), k
    e = R.Eval.__new__(R.Eval); e.torch = torch
    got = e.takes(m, e._pack([R.prefix_ids(*r) for r in R.probe_rows(ev)])).reshape(-1, 3)
    want = {(r["probe_id"], r["role"]): r["L_full"] for r in W6R.score(m, pr, "sym")}
    for i, r in enumerate(pr):
        for j, role in enumerate(("aligned", "other", "neutral")):
            assert got[i, j] == pytest.approx(want[(r["probe_id"], role)], abs=1e-3)
