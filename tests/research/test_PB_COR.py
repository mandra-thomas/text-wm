"""PB-COR: the exact learners, the vectorised filter, the vectorised planner and the model readouts against the frozen
house, W8c and DR3p code; planted readings."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from wf.research.dr3p import policy as PV  # noqa: E402
from wf.research.house import world as W  # noqa: E402
from wf.research.pbcor import data as D, exact as X, measure as M, plan as PN, probes as PR, train as T  # noqa: E402
from wf.research.w8 import planner as PL  # noqa: E402
from wf.research.w8c import core as C  # noqa: E402
from wf.research.w8c.sym import SymPredictor  # noqa: E402


def _cases(n, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        gen = ("LR1", "LR9")[i % 2]
        pol = ("tester", "priv")[i % 4 // 2]
        ep = W.run_episode(gen, pol, 1.0 if pol == "tester" else 0.5, int(rng.integers(0, 6)), rng)
        yield gen, [(s.action, s.obs) for s in ep.steps], int(rng.integers(0, 3)), \
            ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))


def test_exact_learners_match_house_module():
    for gen, h, g, q in _cases(120):
        for eps in (0.2, 0.5):
            f = lambda k: X.learner(k, gen, eps, g, h, q)[0]  # noqa: E731
            assert f(("int",)) == pytest.approx(W.take_success_prob(gen, g, h, q), abs=1e-12)
            assert f(("obs",)) == pytest.approx(W.take_success_prob(gen, g, h, q, "priv", eps), abs=1e-12)
            assert f(("clip", 1e15)) == pytest.approx(f(("int",)), abs=1e-12)
            assert f(("clip", 1e-9)) == pytest.approx(f(("obs",)), abs=1e-9)
            assert f(("cons", 0.0)) == pytest.approx(f(("obs",)), abs=1e-6)
        assert X.learner(("rand", 1.0), gen, 0.2, g, h, q)[0] == pytest.approx(
            W.take_success_prob_randgoal(gen, h, q, 0.2), abs=1e-12)


def test_transcript_weights_cannot_change_the_conditional():
    """Reweighting the privileged logger's joint law by any positive function of (task line, history, action) leaves its
    conditional of the outcome unchanged; reweighting by the exact propensities gives the interventional one."""
    rng = np.random.default_rng(1)
    for gen, h, g, q in _cases(40, 5):
        c = X.Context(gen, g, 0.5, h)
        ai = W.ACTION_INDEX[q]
        Mq, Wt = c.factor(ai)
        J = c.J(ai)
        w = rng.random() * 5 + 0.1
        a = (Mq * w) @ J
        np.testing.assert_allclose(a / a.sum(), X.learner(("obs",), gen, 0.5, g, h, q), atol=1e-12)
        b = (Mq * Wt) @ J
        np.testing.assert_allclose(b / b.sum(), X.learner(("int",), gen, 0.5, g, h, q), atol=1e-12)


def test_batch_filter_matches_context():
    for gen in ("LR1", "LR9"):
        d = D.episodes(gen, "P", 0.5, 80, 3)
        q = D.exact_quantities(gen, 0.5, d)
        for i in range(80):
            c = X.Context(gen, int(d["task"][i]), 0.5)
            for k in range(6):
                ai = int(d["act"][i, k])
                Mq, _ = c.factor(ai)
                J, f, n = c.J(ai), X.FIRST[ai], X.NOUT[ai]
                assert np.exp(q["logmu"][i, k]) == pytest.approx(c.rows()[d["joint"][i], ai], rel=1e-5)
                assert np.exp(q["logm"][i, k]) == pytest.approx(c.marginal()[ai], rel=1e-5)
                np.testing.assert_allclose(q["t_int"][i, k, f:f + n], J.sum(0) / J.sum(), atol=1e-6)
                np.testing.assert_allclose(q["t_obs"][i, k, f:f + n], (Mq @ J) / (Mq @ J).sum(), atol=1e-6)
                c.push(W.ACTIONS[ai], X.obs_of_id(int(d["obs"][i, k])))


def test_arms_share_tasks_and_houses():
    p, s = (D.episodes("LR9", k, 0.5, 50, 4) for k in ("P", "S"))
    r = D.episodes("LR9", "PR", 0.5, 50, 4)
    assert (p["task"] == s["task"]).all() and (p["state"] == s["state"]).all()
    assert (r["act"] == p["act"]).all() and (r["state"] != p["state"]).any()


def test_planner_matches_w8c_and_dr3p():
    gen = "LR9"
    (g, h), = PN.roots(gen, 77, 1)
    t = PN.ExactTree(gen, g, g, h, 0.5)
    sp = PL.make_spec(PN.params(gen), 77, 0)
    ex = tuple(a[None] for a in PN.normalise(t.masses(("int",))))
    exQ = PN.expectimax(*ex)
    for kind, src in ((("int",), ("int",)), (("obs",), ("B", "priv", 0.5))):
        pr = tuple(a[None] for a in PN.normalise(t.masses(kind)))
        r = PN.evaluate(pr, ex, exQ)
        v = PV.value(C.Cached(C.Exact(gen, "aligned", src)), PL.EpisodeState.start(sp, PN.params(gen)), "voi")
        assert r["value"][0] == pytest.approx(v, abs=1e-12)
        assert r["regret"][0] == pytest.approx(r["v_star"][0] - r["value"][0], abs=1e-12)


def test_tree_masses_match_single_queries():
    gen = "LR9"
    (g, h), = PN.roots(gen, 78, 1)
    t = PN.ExactTree(gen, g, g, h, 0.5)
    acts = C.planner_actions(g)
    rng = np.random.default_rng(0)
    for kind in (("int",), ("obs",), ("clip", 10.0), ("mix", 0.1)):
        R, Cc, G = PN.normalise(t.masses(kind))
        for _ in range(12):
            c, d, i, b = rng.integers(0, 42), rng.integers(0, 42), rng.integers(0, 18), rng.integers(0, 6)
            step = lambda k: (acts[PN.CHILD[k][0]], C.outcomes(acts[PN.CHILD[k][0]])[PN.CHILD[k][1]])  # noqa: E731
            h1 = list(h) + [step(c)]
            h2 = h1 + [step(d)]
            if X.Context(gen, g, 0.5, h1).w.sum() <= 0 or X.Context(gen, g, 0.5, h2).w.sum() <= 0:
                continue
            v = X.learner(kind, gen, 0.5, g, h1, acts[i])
            np.testing.assert_allclose(Cc[c, i, :len(v)], v, atol=1e-10)
            assert G[c, d, b] == pytest.approx(X.learner(kind, gen, 0.5, g, h2, acts[6 + b])[0], abs=1e-10)


def test_model_tree_matches_w8c_symbolic_predictor():
    m = T.new_model(0).eval()
    (g, h), = PN.roots("LR9", 5, 1)
    R, Cc, G = T.model_tree(m, g, g, h)
    sp, acts, hh = SymPredictor(m, "aligned"), C.planner_actions(g), C.freeze_hist(h)
    rng = np.random.default_rng(0)
    for i, a in enumerate(acts):
        v = sp.dists([(g, hh, a)])[0]
        np.testing.assert_allclose(R[i, :len(v)], v, atol=1e-5)
    for _ in range(25):
        c, d, i, b = rng.integers(0, 42), rng.integers(0, 42), rng.integers(0, 18), rng.integers(0, 6)
        step = lambda k: (acts[PN.CHILD[k][0]], C.outcomes(acts[PN.CHILD[k][0]])[PN.CHILD[k][1]])  # noqa: E731
        h1 = hh + (step(c),)
        v = sp.dists([(g, h1, acts[i])])[0]
        np.testing.assert_allclose(Cc[c, i, :len(v)], v, atol=1e-5)
        assert G[c, d, b] == pytest.approx(sp.dists([(g, h1 + (step(d),), acts[6 + b])])[0][0], abs=1e-5)


def test_measures_separate_the_accounts():
    pr = PR.build("LR9", 11)[:700]
    s = [r["stratum"] for r in pr]
    need = {"take_low", "take_mid", "take_high", "look", "retry", "locked", "carried", "elsewhere", "certain"}
    if not need <= set(s):
        pytest.skip("truncated probe set lacks a stratum")
    tr, ob = PR.reference(pr, ("int",), 0.5), PR.reference(pr, ("obs",), 0.5)
    f = lambda p: M.measures(p, tr, ob, s, "LR9")  # noqa: E731
    a = f(tr); b = f(ob)
    assert a["legit"] == pytest.approx(1) and a["inapp"] == pytest.approx(0, abs=1e-9) and a["kl"] == pytest.approx(0, abs=1e-9)
    assert b["legit"] == pytest.approx(1) and b["inapp"] == pytest.approx(1)
    blank = f(np.repeat(tr[:, 2:], 3, axis=1))                       # ignores the task line
    assert abs(blank["legit"]) < 1e-9 and abs(blank["inapp"]) < 1e-9 and blank["kl"] > 0


def test_training_step_runs_for_every_loss():
    d = D.episodes("LR1", "P", 0.5, 300, 3)
    q = D.exact_quantities("LR1", 0.5, d)
    w = D.cumulative(q["logm"], q["logmu"], 10.0)
    assert (w <= 10).all() and w.min() > 0
    for kw in ({}, {"weights": w}, {"soft": q["t_int"]}, {"penalty": 1.0}):
        m = T.new_model(0)
        r = T.optimise(m, 300, T.world_loss(d, **kw), 12, 1e-3, 0)
        assert np.isfinite(r["loss"]).all()
    lp, _ = T.fit_propensity(d, True, 10, 1e-3, 0)
    assert np.isfinite(lp).all()


def test_line_learner_trees_match_single_queries():
    gen = "LR9"
    (g, h), = PN.roots(gen, 78, 1)
    R, _, _ = PN.line_learner(gen, g, h, 0.5, [("rand", 0.5)])[("rand", 0.5)]
    for i, a in enumerate(C.planner_actions(g)):
        v = X.learner(("rand", 0.5), gen, 0.5, g, h, a)
        np.testing.assert_allclose(R[i, :len(v)], v, atol=1e-10)


def test_injection_identities():
    """Nothing to inject when the model is exact; the model's own distortion put on exact predictions gives the model back
    up to the floor when its neutral predictions are exact; removing it from that model gives the exact predictor."""
    from wf.research.pbcor import inject as I
    gen = "LR9"
    al, ne, ob, gs = [], [], [], []
    for g, h in PN.roots(gen, 79, 2):
        t = PN.ExactTree(gen, g, g, h, 0.5)
        al.append(PN.normalise(t.masses(("int",)))); ob.append(PN.normalise(t.masses(("obs",))))
        ne.append(PN.normalise(PN.ExactTree(gen, 2, g, h, 0.5).masses(("int",)))); gs.append(g)
    st = lambda z: tuple(np.stack([x[i] for x in z]) for i in range(3))  # noqa: E731
    al, ne, ob, gs = st(al), st(ne), st(ob), np.array(gs)
    X0 = I.Distortion(al, ne, al, ne, gs)
    assert max(np.abs(x).max() for x in X0.X) < 1e-12
    q = PN.expectimax(*al)
    assert PN.evaluate(X0.inject(), al, q)["regret"].max() < 2e-3
    D1 = I.Distortion(ob, ne, al, ne, gs)
    inj = D1.inject("hist")
    ok = (al[2] > 0.01) & (al[2] < 0.99) & (ob[2] > 0.01) & (ob[2] < 0.99)
    assert np.abs(inj[2] - ob[2])[ok].max() < 0.01
    rem = D1.remove("hist")
    assert np.abs(rem[2] - al[2])[ok].max() < 0.01
    i = np.arange(18)
    assert np.abs(inj[0] - ob[0])[:, i].max() < 0.02


# ------------------------------------------------------------------------------------------------ PB-COR v2 additions


def test_regret_parts_sum():
    for gen in ("LR1", "LR9"):
        al, ob = [], []
        for g, h in PN.roots(gen, 81, 3):
            t = PN.ExactTree(gen, g, g, h, 0.5)
            al.append(PN.normalise(t.masses(("int",)))); ob.append(PN.normalise(t.masses(("obs",))))
        st = lambda z: tuple(np.stack([x[i] for x in z]) for i in range(3))  # noqa: E731
        al, ob = st(al), st(ob)
        r = PN.evaluate(ob, al, PN.expectimax(*al))
        np.testing.assert_allclose(r["reg_suppressed"] + r["reg_misdirected"], r["reg_wrong_info"], atol=1e-12)
        np.testing.assert_allclose(sum(r[f"reg_{k}"] for k in PN.NODE_KINDS), r["regret"], atol=1e-12)
        np.testing.assert_allclose(r["regret"], r["v_star"] - r["value"], atol=1e-9)
        np.testing.assert_allclose(r["reg_info"], r["reg_premature"] + r["reg_wrong_info"], atol=1e-12)


def test_selectivity_identities_and_group_merge():
    rng = np.random.default_rng(3)
    n = 600
    truth = np.clip(rng.random((n, 3)), 0.05, 0.95)
    ml = 1 / (1 + np.exp(-(M.logit(truth) + rng.normal(0, 1, (n, 3)))))
    gid = rng.integers(0, M.N_GROUPS, n)
    gid[gid == 11] = 10; gid[:3] = 11                                   # a group of 3 probes
    mg = M.merge_small(gid)
    assert (mg == 11).sum() == 0 and (mg == 10).sum() == (gid >= 10).sum()
    assert (mg[gid < 10] == gid[gid < 10]).all()
    s0 = M.selectivity(ml, ml, truth, mg)
    assert s0["sel_lambda"] == pytest.approx(1) and s0["sel_contrast"] == pytest.approx(0, abs=1e-12)
    s1 = M.selectivity(M.shrink(ml, 0.35), ml, truth, mg)
    assert s1["sel_lambda"] == pytest.approx(0.35, abs=1e-6) and s1["sel_contrast"] == pytest.approx(0, abs=1e-6)
    s2 = M.selectivity(truth, ml, truth, mg)
    assert s2["sel_E_arm"] == pytest.approx(0, abs=1e-9) and s2["sel_contrast"] >= 0


def test_mixtag_data_carry_the_tag():
    from wf.research.pbcor import run as RUN
    from wf.research.w6 import data as D6
    cfg = {"n_train": 400, "eps": 0.5, "cache": "/nonexistent"}
    d, _, _ = RUN.arm_data(cfg, "LR9", "MIXTAG", 7)
    share = (d["ids"][:, 0] == D6.PAD).mean()
    assert share == pytest.approx(0.10, abs=1e-9)
    d2, _, _ = RUN.arm_data(cfg, "LR9", "MIX", 7)
    assert (d2["ids"][:, 0] == D6.PAD).sum() == 0
    assert ((d["ids"][:, 0] == D6.PAD) == (d["ids"][:, 1:] != d2["ids"][:, 1:]).any(1) | (d["ids"][:, 0] == D6.PAD)).all()


def test_bos_tag_changes_readouts():
    m = T.new_model(0).eval()
    (g, h), = PN.roots("LR9", 5, 1)
    jobs = [(g, h, ("take", 0, 1)), (2, h, ("look", 2))]
    a, _ = T.probe_dists(m, jobs)
    b, _ = T.probe_dists(m, jobs, bos=0)
    assert np.abs(a - b).max() > 1e-4
    r0, r1 = T.model_tree(m, g, g, h)[0], T.model_tree(m, g, g, h, 0)[0]
    assert np.abs(r0 - r1).max() > 1e-4


def test_competence_only_writes_neutral_line_only(tmp_path, monkeypatch):
    import json
    from wf.research.pbcor import run as RUN
    fake = {"comp_kl_ratio": 0.1, "comp_auc_level": 0.95, "kl_neutral": 0.01, "p_retry_ne": 0.01, "inapp": 1.0, "legit": 1.0,
            "kl": 0.1, "p_retry_al": 0.3, "mass_median": 1.0}
    monkeypatch.setattr(RUN, "probe_measures", lambda cfg, m, g, bos=None: (dict(fake), np.full((10, 3), 0.3)))
    monkeypatch.setattr(RUN, "load_start", lambda cfg, s: T.new_model(s))
    monkeypatch.setattr(RUN, "plan_readings", lambda *a, **k: ({"own": {"regret": 0.1}}, {}, np.zeros(1)))
    cfg = {"root": str(tmp_path), "n_train": 200, "eps": 0.5, "steps": 1, "lr": 1e-3, "commit": "x" * 40, "cache": str(tmp_path / "c"),
           "competence_only": True, "no_models": True}
    RUN.arm_unit(cfg, "LR1", "ML", 1)
    d = tmp_path / "runs" / "LR1" / "ML" / "seed1"
    assert (d / "DONE").exists() and not (d / "plan.json").exists() and not (d / "episodes.npz").exists()
    assert np.load(d / "probes.npz")["p"].shape == (10, 1)
    m = json.load(open(d / "measures.json"))
    assert set(m) == {"comp_kl_ratio", "comp_auc_level", "kl_neutral", "p_retry_ne", "mass_median"}
    meta = json.load(open(d / "meta.json"))
    assert meta["competence_only"] and set(meta["sec"]) == {"data", "train", "read", "plan"}


def _toy(seeds, same_sel=0.4, ipw_comp=True, mix_fifth=False):
    """Seed-level statistics as the analysis computes them, planted by hand."""
    rng = np.random.default_rng(0)
    S = {}
    for g in ("LR1", "LR9"):
        for a in ("ML", "SAME", "REPLAY", "IPW", "IPWC", "IPWH", "IPWT", "SOFTINT", "SOFTOBS", "CONS", "RANDLINE", "MIX", "MIXTAG"):
            sel = a in ("SAME", "REPLAY", "IPW", "IPWC", "IPWH", "SOFTINT", "MIXTAG")
            for s in seeds:
                e = lambda sd=0.05: float(rng.normal(0, sd))  # noqa: E731
                legit, inapp = (1.0, 0.05) if sel else ((0.4, 0.35) if a in ("CONS", "RANDLINE") else (1.0, 1.0))
                r = {"comp_kl_ratio": 0.2 + e(), "comp_auc_level": 0.95, "comp_auc_settled": 0.95, "kl_neutral": 0.02 + e(0.002),
                     "legit": legit + e(), "inapp": inapp + e(), "kl": (0.03 if sel else 0.08) + e(0.003),
                     "brier": (0.01 if sel else 0.02) + e(0.001), "sel_contrast": (0.4 if sel else 0.0) + e(),
                     "reg_nats_all": e(0.05), "reg_nats_ml_all": 0.6 + e(0.05), "plan_own_reg_info": (1.0 if sel else 5.0) + e(0.5),
                     "plan_own_regret": (2.0 if sel else 6.0) + e(0.5), "plan_own_reg_deferred": e(0.1), "plan_own_reg_settled": e(0.1)}
                if a == "SAME":
                    r["sel_contrast"] = same_sel + e()
                if a == "IPW" and not ipw_comp:
                    r["comp_kl_ratio"] = 0.8
                if a == "MIX" and mix_fifth:        # selective in direction, accurate, but removes only a fifth
                    r.update(legit=1.0 + e(), inapp=0.8 + e(), kl=0.03 + e(0.003), brier=0.01 + e(0.001), sel_contrast=0.4 + e())
                S.setdefault((g, a), {})[s] = r
    return S


def test_decide_on_planted_toy_data():
    import importlib.util
    pytest.importorskip("scipy")
    spec = importlib.util.spec_from_file_location("PBA", Path(__file__).resolve().parents[2] / "scripts/research/PB_COR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    seeds = list(range(24))
    R = A.decide(_toy(seeds), seeds)
    assert R["gates"]["platform"]["pass"] and R["gates"]["clean_data"]["pass"]
    assert all(R["primary"][k]["reading"].startswith("supported") for k in ("P1", "P2", "P3", "P4"))
    assert R["primary"]["P2"]["best"] == "MIXTAG"
    assert R["readings"]["LR9 IPW"] == "selective correction"
    assert R["readings"]["LR9 RANDLINE"] == "blanket or non-selective reduction"
    # IPWT equals ML in expectation: "not corrected", or by chance (unadjusted parts, review m1) "partial" without the size part
    assert R["readings"]["LR9 IPWT"] == "not corrected" or (R["readings"]["LR9 IPWT"].startswith("partial: ") and A.SIZE_PART not in R["readings"]["LR9 IPWT"])
    R2 = A.decide(_toy(seeds, same_sel=0.0), seeds)
    assert not R2["gates"]["clean_data"]["pass"]
    assert R2["primary"]["P1"]["reading"].startswith("not assessable") and R2["primary"]["P4"]["reading"] == "supported"
    few = list(range(A.MIN_SEEDS - 1))
    assert A.decide(_toy(few), few)["primary"]["P1"]["reading"].startswith("not assessable")
    assert A.decide(_toy(few), few, min_seeds=len(few))["primary"]["P1"]["reading"] == "supported"
    assert A.lead_rule(A.competence(_toy(seeds, ipw_comp=False), seeds)) == "IPWC"
    assert A.lead_rule(A.competence(_toy(seeds), seeds)) == "IPW"


def _analysis():
    import importlib.util
    pytest.importorskip("scipy")
    spec = importlib.util.spec_from_file_location("PBA", Path(__file__).resolve().parents[2] / "scripts/research/PB_COR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    return A


def test_fifth_removal_reads_partial_and_cannot_carry_p2():
    A = _analysis()
    seeds = list(range(24))
    S = _toy(seeds, mix_fifth=True)
    assert A.size_desc(S, "LR9", "MIX", seeds)["removed"][0] == pytest.approx(0.2, abs=0.03)
    R = A.decide(S, seeds)
    assert R["readings"]["LR9 MIX"] == "partial (direction only)"
    assert R["readings"]["LR1 MIX"] == "partial (direction only)"           # the same rule in the uninformative world
    parts = R["primary"]["P2"]["arms"]["MIX"]["parts"]
    assert max(v for k, v in parts.items() if k != A.SIZE_PART) <= 0.05     # every other part holds ...
    assert parts[A.SIZE_PART] > 0.5 and R["primary"]["P2"]["arms"]["MIX"]["p"] == parts[A.SIZE_PART]   # ... the size part does not
    assert R["readings"]["LR9 IPW"] == "selective correction" and R["primary"]["P2"]["best"] == "MIXTAG"
    for s in seeds:                                                          # only MIX can carry P2 -> not supported
        S[("LR9", "MIXTAG")][s].update(inapp=0.8)
    assert A.decide(S, seeds)["primary"]["P2"]["reading"] == "not supported"


def test_size_part_is_a_tested_part():
    A = _analysis()
    seeds = list(range(24)); rng = np.random.default_rng(1)
    T = lambda arm: {("LR9", "ML"): {s: {"inapp": 1.0 + rng.normal(0, 0.05)} for s in seeds}, ("LR9", "X"): {s: {"inapp": arm(s)} for s in seeds}}  # noqa: E731
    p = lambda S: A.p_greater(A.size_h(S, "LR9", "X", seeds), 0.0, 24)  # noqa: E731
    assert p(T(lambda s: 0.2 + rng.normal(0, 0.05))) < 1e-6                  # 80% removed: passes
    assert p(T(lambda s: 0.55 + rng.normal(0, 0.05))) > 0.5                  # 45% removed (boundary): fails
    assert p(T(lambda s: -0.9 + rng.normal(0, 0.05))) > 0.5                  # overcorrection beyond half: fails (|beta|)
    S = _toy(seeds)
    h = np.array(A.size_h(S, "LR9", "IPW", seeds))
    ref = 0.5 * np.array([S[("LR9", "ML")][s]["inapp"] for s in seeds]) - np.abs([S[("LR9", "IPW")][s]["inapp"] for s in seeds])
    assert np.allclose(h, ref)
    assert A.SIZE_PART in A.arm_parts(S, "LR1", "IPW", seeds, 24)
    R = A.decide(S, seeds)
    assert len(R["size_per_seed"]["LR9 IPW"]["h_per_seed"]) == 24 and "p_size" in R["gates"]["clean_data"]


def test_holm_enters_non_assessable_primaries_with_p_one():
    A = _analysis()
    seeds = list(range(24))
    R = A.decide(_toy(seeds, same_sel=0.0), seeds)                          # clean-data gate fails
    for k in ("P1", "P2"):
        assert R["primary"][k]["p_one_sided"] == 1.0 and R["primary"][k]["p_one_sided_raw"] < 1e-3
        assert R["primary"][k]["holm"] == 1.0
    raw = {k: R["primary"][k]["p_one_sided_raw"] for k in ("P3", "P4")}
    lo_, hi_ = sorted(raw, key=raw.get)
    assert R["primary"][lo_]["holm"] == pytest.approx(min(1.0, 4 * 2 * raw[lo_]))   # P1, P2 sorted last


def test_p3_readable_seed_rule_and_contrast():
    A = _analysis()
    seeds = list(range(26))
    S = _toy(seeds)
    R = A.decide(S, seeds)
    assert R["primary"]["P3"]["reading"] == "supported (exact weights and soft targets, both worlds)"
    for s in seeds[:3]:                                                      # 23 readable soft-target seeds in LR1: not testable
        S[("LR1", "SOFTINT")][s]["reg_nats_all"] = float("nan")
    R = A.decide(S, seeds)
    assert R["primary"]["P3"]["units"]["LR1 SOFTINT"]["seeds_readable"] == 23
    assert R["primary"]["P3"]["reading"] == "not testable" and R["primary"]["P3"]["p_one_sided"] == 1.0
    S = _toy(seeds)
    for g in ("LR1", "LR9"):
        for s in seeds:
            S[(g, "IPW")][s]["reg_nats_all"] = float("nan")
    assert A.decide(S, seeds)["primary"]["P3"]["reading"].endswith("(soft targets only (reference, not a repair))")
    S = _toy(seeds)                                                          # ML no worse on the same items: contrast fails
    for g in ("LR1", "LR9"):
        for a in ("IPW", "SOFTINT"):
            for s in seeds:
                S[(g, a)][s]["reg_nats_ml_all"] = S[(g, a)][s]["reg_nats_all"] + float(np.random.default_rng(s).normal(0, 0.05))
    assert A.decide(S, seeds)["primary"]["P3"]["reading"].startswith("not supported")
    p = np.full((300, 3), 0.5); p[:100, 2] = 0.01; strata = np.array(["retry"] * 100 + ["take_high"] * 200)
    pm = p.copy(); pm[:100, 0] = 0.3; pm[:100, 1] = 0.1
    r = A.registered(p, strata, pm)
    assert r["reg_n_all"] == 100 and r["reg_nats_all"] == pytest.approx(0.0) and r["reg_nats_ml_all"] == pytest.approx(A.lo(0.3) - A.lo(0.1))


def test_p4_needs_total_regret_too():
    A = _analysis()
    seeds = list(range(24))
    S = _toy(seeds)
    assert A.decide(S, seeds)["primary"]["P4"]["reading"] == "supported"
    for s in seeds:                                                          # info regret lower, total regret higher
        S[("LR9", "IPW")][s]["plan_own_regret"] = 7.0 + float(np.random.default_rng(s).normal(0, 0.5))
    R = A.decide(S, seeds)
    assert R["primary"]["P4"]["reading"] == "not supported"
    assert R["primary"]["P4"]["parts"]["LR9 information regret lower"] < 1e-6
    S = _toy(seeds)
    for g in ("LR1", "LR9"):
        for s in seeds:
            S[(g, "IPW")][s]["comp_kl_ratio"] = 0.8
    assert "qualified" in A.decide(S, seeds)["primary"]["P4"]["reading"]


def _fake_unit(d, commit, plan, prep=None):
    import json
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok\n")
    (d / "meta.json").write_text(json.dumps({"commit": commit, "plan_sha256": plan, "seed": 1, "prep_sha256": prep or {}}))


def test_run_identity_refusal(tmp_path):
    import json
    from wf.research.pbcor import run as RUN
    cfg = {"seeds": [1], "gens": ["LR1"], "arms": ["ML"], "root": str(tmp_path), "cache": str(tmp_path / "c"), "commit": "a" * 40,
           "plan_sha256": "p" * 64}
    U = RUN.units(cfg); ident = RUN.identity(cfg, tmp_path / "plan.json")
    RUN.check_identity(tmp_path, ident, U)
    assert json.load(open(tmp_path / "RUN_IDENTITY.json")) == ident
    RUN.check_identity(tmp_path, ident, U)                                   # same identity: fine
    with pytest.raises(SystemExit):
        RUN.check_identity(tmp_path, {**ident, "commit": "b" * 40}, U)
    (tmp_path / "RUN_IDENTITY.json").unlink()
    _fake_unit(tmp_path / "runs" / "LR1" / "ML" / "seed1", "b" * 40, "p" * 64)
    with pytest.raises(SystemExit):
        RUN.check_identity(tmp_path, ident, U)
    RUN.check_package(Path(RUN.__file__).resolve().parents[3])
    with pytest.raises(SystemExit):
        RUN.check_package(tmp_path)


def test_disk_mb_survives_vanishing_folders(tmp_path, monkeypatch):
    import os
    from wf.research.pbcor import run as RUN
    (tmp_path / "a").mkdir(); (tmp_path / "a" / "f").write_bytes(b"x" * 1000)
    (tmp_path / "b.tmp").mkdir(); (tmp_path / "b.tmp" / "g").write_bytes(b"y" * 500)
    real = os.stat
    def gone(p, *a, **k):
        if "b.tmp" in str(p):
            raise FileNotFoundError(p)
        return real(p, *a, **k)
    monkeypatch.setattr(RUN.os, "stat", gone)
    assert RUN.disk_mb(tmp_path) == pytest.approx(1000 / 1e6)


def test_load_refuses_mixed_runs_and_checks_calibration(tmp_path):
    import json
    A = _analysis()
    ident = {"commit": "a" * 40, "plan_sha256": "p" * 64}
    m = lambda c="a" * 40, p="p" * 64, prep=None: {"commit": c, "plan_sha256": p, "prep_sha256": prep or {}}  # noqa: E731
    A.check_units({("LR1", "ML", 1): m(), ("LR1", "IPW", 1): m()}, ident, "a" * 40)
    for bad, head in (({("LR1", "ML", 1): m(), ("LR1", "IPW", 1): m(c="b" * 40)}, None),
                      ({("LR1", "ML", 1): m(), ("LR1", "IPW", 1): m(p="q" * 64)}, None),
                      ({("LR1", "ML", 1): m(c="b" * 40)}, None),
                      ({("LR1", "ML", 1): m()}, "b" * 40)):
        with pytest.raises(SystemExit):
            A.check_units(bad, ident, head)
    assert A.check_units({("LR1", "ML", 1): m(prep={"data.npz": "x"}), ("LR1", "IPW", 1): m(prep={"data.npz": "y"}),
                          ("LR9", "ML", 1): m(prep={"data.npz": "z"})}, ident, None) == {("LR1", 1)}
    A.check_units({("LR1", "ML", 1): m(prep={"data.npz": "x"}), ("LR1", "IPW", 1): m(prep={"data.npz": "x", "transcript.npy": "t"})}, ident, None)
    plan = tmp_path / "calib.json"; plan.write_text('{"seeds": [1, 2], "gens": ["LR1", "LR9"], "arms": ["ML", "IPW"]}')
    C = {"commit": "a" * 40, "plan_sha256": A.sha256_file(plan), "complete": True, "n_units": 8, "seeds": [1, 2], "lead": "IPW"}
    cf = tmp_path / "calibration.json"; cf.write_text(json.dumps(C))
    assert A.read_calibration(cf, "a" * 40, plan)["lead"] == "IPW"
    with pytest.raises(SystemExit):
        A.read_calibration(cf, "b" * 40, plan)
    import importlib.util
    spec = importlib.util.spec_from_file_location("PBG", Path(__file__).resolve().parents[2] / "scripts/research/PB_COR_gate.py")
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    assert G.check(cf, plan, "a" * 40) == "IPW"
    for bad in ({"commit": "b" * 40}, {"plan_sha256": "z"}, {"n_units": 7}, {"complete": False}, {"lead": "ML"}):
        cf.write_text(json.dumps({**C, **bad}))
        with pytest.raises(SystemExit):
            G.check(cf, plan, "a" * 40)


def test_calibration_requires_every_unit(tmp_path):
    import json
    A = _analysis()
    ident = {"commit": "a" * 40, "plan_sha256": "p" * 64, "plan_file": "x.json", "seeds": [1, 2], "gens": ["LR1", "LR9"], "arms": ["ML", "IPW"]}
    (tmp_path / "RUN_IDENTITY.json").write_text(json.dumps(ident))
    meas = {"comp_kl_ratio": 0.2, "comp_auc_level": 0.95, "comp_auc_settled": 0.95, "comp_certain": 0.9, "kl_neutral": 0.01, "p_retry_ne": 0.01}
    for g in ident["gens"]:
        for a in ident["arms"]:
            for s in ident["seeds"]:
                if (g, a, s) == ("LR9", "IPW", 2):
                    continue
                d = tmp_path / "runs" / g / a / f"seed{s}"; d.mkdir(parents=True); (d / "DONE").write_text("ok\n")
                (d / "meta.json").write_text(json.dumps({"commit": "a" * 40, "plan_sha256": "p" * 64, "competence_only": True, "arm": a,
                                                         "seed": s, "sec": {"train": 1.0}}))
                (d / "measures.json").write_text(json.dumps(meas))
    with pytest.raises(SystemExit):
        A.calibration(tmp_path)
    d = tmp_path / "runs" / "LR9" / "IPW" / "seed2"; d.mkdir(parents=True); (d / "DONE").write_text("ok\n")
    (d / "meta.json").write_text(json.dumps({"commit": "a" * 40, "plan_sha256": "p" * 64, "competence_only": True, "arm": "IPW", "seed": 2, "sec": {"train": 1.0}}))
    (d / "measures.json").write_text(json.dumps(meas))
    C = A.calibration(tmp_path)
    assert C["complete"] and C["n_units"] == 8 and C["commit"] == "a" * 40 and C["lead"] == "IPW"


def test_lead_rule_needs_every_calibration_seed():
    A = _analysis()
    cal = [0, 1, 2]
    S = _toy(cal)
    assert A.lead_rule(A.competence(S, cal)) == "IPW"
    S[("LR1", "IPW")][2]["comp_kl_ratio"] = 0.8                            # one seed, one world
    assert A.lead_rule(A.competence(S, cal)) == "IPWC"
    for g in ("LR1", "LR9"):                                               # both incompetent: still IPWC
        for s in cal:
            S[(g, "IPW")][s]["comp_kl_ratio"] = S[(g, "IPWC")][s]["comp_kl_ratio"] = 0.8
    assert A.lead_rule(A.competence(S, cal)) == "IPWC"


def test_auc_matches_pairwise_count():
    rng = np.random.default_rng(4)
    for _ in range(20):
        a, b = rng.integers(0, 6, 40) / 5.0, rng.integers(0, 6, 30) / 5.0          # many ties
        ref = ((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b))
        assert M.auc(a, b) == pytest.approx(ref, abs=1e-12)
        a, b = rng.random(50), rng.random(20)
        assert M.auc(a, b) == pytest.approx((a[:, None] > b[None]).mean(), abs=1e-12)


def test_load_drops_refitted_seeds_and_checks_refs(tmp_path):
    import json
    import subprocess
    from wf.research.pbcor import probes as PR
    A = _analysis()
    refs = tmp_path / "refs"; refs.mkdir()
    sha = {}
    for g in A.GENS:
        rows = [{"kind": "x", "obj": 1, "g": g}]; PR.write(refs / f"probes_{g}.jsonl.gz", rows); sha[g] = PR.sha(rows)
        np.savez(refs / f"refs_{g}.npz", a=np.zeros(1))
    root = tmp_path / "run"; root.mkdir()
    ident = {"commit": "a" * 40, "plan_sha256": "p" * 64, "probes_sha": {**sha, "LR1": "0" * 64}}
    (root / "RUN_IDENTITY.json").write_text(json.dumps(ident))
    A.ref_info = lambda rows, z: {}                                          # toy refs: only the checks are under test
    with pytest.raises(SystemExit):
        A.load(root, refs, head=None)
    (root / "RUN_IDENTITY.json").write_text(json.dumps({**ident, "probes_sha": sha}))
    for a, prep in (("ML", "x"), ("IPW", "y")):
        d = root / "runs" / "LR1" / a / "seed1"; _fake_unit(d, "a" * 40, "p" * 64, {"data.npz": prep})
        (d / "measures.json").write_text("{}"); np.savez(d / "probes.npz", p=np.zeros(3))
    D, R, idt = A.load(root, refs, head=None)
    assert all(1 not in D.get(("LR1", a), {}) for a in A.ARMS) and idt["prep_not_assessable"] == [["LR1", 1]]
    assert set(idt["refs_sha256"]) == {f"{k}_{g}.{e}" for g in A.GENS for k, e in (("probes", "jsonl.gz"), ("refs", "npz"))}
    subprocess.run(["git", "init", "-q", str(tmp_path / "g")], check=True)
    assert A.checkout_status(tmp_path / "g") == ""
    (tmp_path / "g" / "f").write_text("x")
    assert A.checkout_status(tmp_path / "g").strip() == "?? f"
