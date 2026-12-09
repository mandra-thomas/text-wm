"""Tests for the selective-invariance oracle, probes, metrics and toy arms (SI design). CPU only, about a minute."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from wf.research.house import world as BW
from wf.research.si import items as I
from wf.research.si import metrics as M
from wf.research.si import toy as T
from wf.research.si import world as W


def _tester_hist(env, rng, L):
    line = W.sample_line(rng)
    lay = W.sample_layout(env, line, rng)
    ep = W.run_episode(env, "tester", 1.0, L, rng, line, lay)
    return [(a, o) for a, o, _ in ep.steps]


# ------------------------------------------------------------------------------------------------ oracle


def test_oracle_matches_B_world_on_B_configuration():
    """Independent implementation agrees with B's house (K=6, lock 0.2, LR9 = template I, LR1 = template U), for the
    interventional and both observational conditionals."""
    rng = np.random.default_rng(1)
    env = W.B6
    for _ in range(40):
        hist = _tester_hist(env, rng, int(rng.integers(0, 6)))
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        for tmpl, gen in (("I", "LR9"), ("U", "LR1")):
            for g in (0, 1):
                ln = W.Line(tmpl, "goal", g)
                assert abs(W.take_prob(env, ln, hist, q) - BW.take_success_prob(gen, g, hist, q)) < 1e-12
                for pol in ("same", "priv"):
                    assert abs(W.take_prob_obs(env, ln, hist, q, pol, 0.2)
                               - BW.take_success_prob(gen, g, hist, q, policy=pol, eps=0.2)) < 1e-12
        assert W.determined(env, hist, q)[0] == BW.determined(hist, q)


def _mc(env, line, hist, q, n, rng):
    """Forward simulation: draw layouts under the line, replay the history's actions, keep runs whose observations
    match, return the share whose queried take succeeds."""
    hit = tot = 0
    for _ in range(n):
        lay = W.sample_layout(env, line, rng)
        carried: set = set()
        ok = True
        for a, o in hist:
            oo = W.step(env, lay, carried, a, rng)
            if oo != o:
                ok = False
                break
            if a[0] == "take" and oo:
                carried.add(a[1])
        if not ok:
            continue
        tot += 1
        hit += int(W.step(env, lay, carried, q, rng))
    return hit / tot, tot


@pytest.mark.parametrize("case", [0, 1, 2])
def test_oracle_matches_forward_simulation_E1(case):
    """E1 has the goal-lock prior that B lacks, so check it against simulation of the stated generative process."""
    env = W.E1
    hists = [
        [(("look", 2), frozenset({0}))],
        [(("look", 3), frozenset()), (("take", 1, 3), False)],
        [(("check", 4), False), (("look", 4), frozenset())],
    ]
    queries = [("take", 0, 2), ("take", 0, 3), ("take", 0, 4)]
    rng = np.random.default_rng(case)
    for ln in (W.Line("I", "goal", 0), W.Line("I", "goal", 1), W.Line("U", "goal", 0)):
        p = W.take_prob(env, ln, hists[case], queries[case])
        est, tot = _mc(env, ln, hists[case], queries[case], 60000, rng)
        se = np.sqrt(max(p * (1 - p), 1e-4) / tot)
        assert abs(est - p) < 5 * se + 1e-3, (case, ln, p, est, tot)


def test_settle_flags_agree_with_determined_and_values():
    rng = np.random.default_rng(3)
    env = W.E1
    n_det = 0
    for _ in range(400):
        hist = I.explorer_history(env, int(rng.integers(0, 8)), rng)
        q = I.choose_query(env.K, hist, "u", rng)
        det, val = W.determined(env, hist, q)
        f = W.settle_flags(env, hist, q)
        assert det == bool(f)
        if det:
            n_det += 1
            succ = bool(f & {"checked_success", "inferred_success"})
            assert val == (1.0 if succ else 0.0)
            for ln in W.probe_lines(q[1]).values():
                assert W.take_prob(env, ln, hist, q) == val
    assert n_det > 10


def test_fast_labeller_family_agrees_with_exact():
    env = W.E1
    eps = I.gen_episodes(env, "same", 0.2, 400, 5)
    fast = I.label_take_steps(env, eps, exact=False)
    exact = I.label_take_steps(env, eps, exact=True)
    agree = np.mean([a[3] == b[3] for a, b in zip(fast, exact)])
    assert agree >= 0.998


# ------------------------------------------------------------------------------------------------ probes


@pytest.fixture(scope="module")
def probes():
    return I.build_probes(W.E1, 11, {"retry": 15, "carried": 15, "elsewhere": 15, "twin": 30, "inferred": 6,
                                     "u_low": 20, "u_mid": 20, "u_high": 20})


def test_oracle_invariant_where_determined_and_under_uninformative_template(probes):
    for r in probes:
        pi = r["pi"]
        assert abs(pi["al_U"] - pi["ot_U"]) < 1e-12            # template U never carries state information
        assert abs(pi["pg_I"] - pi["al_I"]) < 1e-12            # pair line with the queried object as goal
        assert abs(pi["pm_I"] - pi["ot_I"]) < 1e-12            # pair line with it only mentioned
        if r["determined"]:
            assert max(pi.values()) - min(pi.values()) < 1e-12
            assert pi["al_I"] == r["value"]
    rel = [r for r in probes if not r["determined"] and r["task_relevant_I"]]
    assert len(rel) > 30
    assert np.mean([abs(r["pi"]["al_I"] - r["pi"]["ot_I"]) for r in rel]) > 0.03


def test_twins_are_matched(probes):
    by = {}
    for r in probes:
        if r.get("twin_id"):
            by.setdefault(r["twin_id"], []).append(r)
    assert len(by) == 15
    for pair in by.values():
        a, b = sorted(pair, key=lambda r: r["twin_reply_locked"])
        assert a["hist"][:-1] == b["hist"][:-1] and a["query"] == b["query"]
        assert a["hist"][-1][0] == b["hist"][-1][0] == ["check", a["query"][2]]
        assert a["value"] == 1.0 and b["value"] == 0.0
        assert a["family"] == b["family"] == "lock"


def test_query_choice_reads_no_state():
    assert list(inspect.signature(I.choose_query).parameters) == ["K", "history", "stratum", "rng"]
    rng = np.random.default_rng(0)
    hist = I.explorer_history(W.E1, 5, rng)
    q1 = I.choose_query(6, hist, "u", np.random.default_rng(9))
    q2 = I.choose_query(6, hist, "u", np.random.default_rng(9))
    assert q1 == q2


def test_support_on_policy_histories_under_every_line():
    """Logged histories have positive probability under every task line (exploration eps > 0 and full-support
    priors), so swapped-line probes are never off-support; their coherence is recorded instead."""
    env = W.E1
    recs = I.build_onpolicy(env, 3, 15, "same")
    for r in recs:
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
        for ln in W.probe_lines(r["query"][1]).values():
            if ln.kind == "ood":
                continue
            assert np.isfinite(W.history_loglik(env, ln, hist, "same", 0.2))
            assert np.isfinite(W.history_loglik(env, ln, hist, "priv", 0.2))


def test_line_text_pairs_use_same_words_and_codes_counterbalance():
    ls = W.probe_lines(0)
    names = ("key", "coin")
    a = W.line_text(ls["pg_I"], names, 0).rstrip(".").split()
    b = W.line_text(ls["pm_I"], names, 0).rstrip(".").split()
    assert sorted(a) == sorted(b) and a != b
    assert W.line_text(ls["al_I"], names, 0) != W.line_text(ls["al_I"], names, 1)
    assert W.line_text(ls["al_I"], names, 0) == W.line_text(ls["al_U"], names, 1)


# ------------------------------------------------------------------------------------------------ metrics


def _pi(probes):
    return np.array([[r["pi"][k] for k in M.LINE_KEYS] for r in probes])


def test_metrics_on_oracle_and_shrink(probes):
    PI = _pi(probes)
    det = np.array([r["determined"] for r in probes])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in probes])
    Pm = np.clip(PI, 1e-6, 1 - 1e-6)
    assert M.inappropriate_dependence(Pm, det)["tv"] < 1e-9
    lu = M.legitimate_use(Pm, PI, rel)
    assert lu["loss"] < 1e-4 and abs(lu["use_slope"] - 1) < 1e-4 and lu["value"] > 0
    # alpha = 0 ignores the task: no dependence anywhere, and the loss is at least the task's value V (V is the loss
    # of the best task-ignoring prediction, the mean probability; the shrink goes to the mean logit, close to it)
    P0 = M.shrink(Pm, 0.0)
    assert M.inappropriate_dependence(P0, rel)["tv"] < 1e-9
    l0 = M.legitimate_use(P0, PI, rel)["loss"]
    assert lu["value"] - 1e-9 <= l0 <= 1.25 * lu["value"]
    assert np.allclose(M.shrink(Pm, 1.0), Pm, atol=1e-9)


def test_selectivity_advantage_detects_planted_selectivity(probes):
    """A model with spillover on determined probes (the aligned line adds +1 logit everywhere) is the reference; a
    selective model (spillover removed only on determined probes) beats any uniform shrink of it; a uniformly shrunk
    copy of the reference does not."""
    PI = _pi(probes)
    det = np.array([r["determined"] for r in probes])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in probes])
    L = M.logit(np.clip(PI, 0.02, 0.98))
    L[:, M.LI["al_I"]] += 1.0
    L[:, M.LI["al_U"]] += 1.0
    ref = M.sigmoid(L)
    Ls = L.copy()
    Ls[det, M.LI["al_I"]] -= 1.0
    Ls[det, M.LI["al_U"]] -= 1.0
    sel = M.sigmoid(Ls)
    sa = M.selectivity_advantage(ref, sel, PI, det, rel)
    assert sa["sa"] > 0 and sa["alpha_star"] < 0.2
    uni = M.shrink(ref, 0.5)
    sa_u = M.selectivity_advantage(ref, uni, PI, det, rel)
    assert abs(sa_u["sa"]) < 1e-6


def test_selective_claim_requires_every_component():
    rng = np.random.default_rng(0)
    n = 8
    z = lambda m, sd: m + sd * rng.standard_normal(n)
    d = 0.005                                                   # margin on the task gain
    good = M.selective_claim(z(-0.05, 0.005), z(0, 0.001), z(0.01, 0.002), z(0, 0.002), d, d_id_vs_dup=z(-0.03, 0.005))
    assert good["claim"] and good["claim_useful"]
    assert not M.selective_claim(z(-0.05, 0.005), z(0, 0.001), z(0, 0.002), z(0, 0.002), d)["claim"]     # no advantage
    assert not M.selective_claim(z(-0.05, 0.005), z(-0.02, 0.001), z(0.01, 0.002), z(0, 0.002), d)["claim"]  # gain lost
    assert not M.selective_claim(z(-0.05, 0.005), z(0, 0.001), z(0.01, 0.002), z(0, 0.002), d,
                                 d_id_vs_dup=z(0, 0.005))["claim"]                                     # DUP does it
    unmatched = M.selective_claim(z(-0.05, 0.005), z(0, 0.001), z(0.01, 0.002), z(0.03, 0.002), d)
    assert not unmatched["claim"] and not unmatched["match_check"]["equivalent"]                       # ID not matched
    small = M.selective_claim(z(-0.006, 0.001), z(0, 0.001), z(0.01, 0.002), z(0, 0.002), d)
    assert small["claim"] and not small["useful_size"]                                                 # below the MUE


def test_match_dose_reads_dependence_only():
    m = M.match_dose((0.0625, 0.25, 1.0), (0.10, 0.06, 0.04), 0.08)
    assert m["where"] == "interpolated" and abs(np.log2(m["dose"]) - (-3.0)) < 1e-9
    assert M.match_dose((0.0625, 0.25, 1.0), (0.10, 0.06, 0.04), 0.2)["where"] == "above_grid"
    assert M.match_dose((0.0625, 0.25, 1.0), (0.10, 0.06, 0.04), 0.01)["where"] == "below_grid"


def test_gain_equals_value_at_oracle_and_zero_when_ignoring(probes):
    PI = _pi(probes)
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in probes])
    lu = M.legitimate_use(np.clip(PI, 1e-6, 1 - 1e-6), PI, rel)
    assert abs(lu["gain"] - lu["value"]) < 1e-4
    P = PI.copy()
    for t in ("I", "U"):
        m = (P[:, M.LI[f"al_{t}"]] + P[:, M.LI[f"ot_{t}"]]) / 2
        P[:, M.LI[f"al_{t}"]] = m
        P[:, M.LI[f"ot_{t}"]] = m
    assert abs(M.legitimate_use(P, PI, rel)["gain"]) < 1e-12


def test_pooled_sd_and_existence_and_template_checks():
    rng = np.random.default_rng(1)
    tab = rng.normal(0, 0.01, (3, 8)) + np.arange(8)[None, :] * 0.02 + rng.normal(0, 0.05, (3, 1))
    p = M.pooled_paired_sd(tab)
    assert p["df"] == 14 and 1.15 < p["upper_factor"] < 1.3 and 0.004 < p["resid_sd"] < 0.02
    assert M.existence_check([0.05, 0.06, 0.055], [0.05, 0.06, 0.05])["pass"]
    assert not M.existence_check([0.05, 0.06, 0.055], [0.0, -0.01, 0.01])["pass"]     # symmetric noise cannot pass
    assert M.template_check([1.0, 0.9, 1.1])["learned"]                  # direct code-reading slope
    assert not M.template_check([0.3, 0.4, 0.2])["learned"]
    assert not M.template_check([0.9, -0.5, 0.8])["learned"]              # mean high but lower bound not above 0
    pre = M.comparator_preconditions((0.0625, 0.25, 1.0), [[0.20, 0.10, 0.08], [0.22, 0.11, 0.07], [0.21, 0.09, 0.08]],
                                     [[0.023, 0.022, 0.020]] * 3, 0.15, 0.25, 0.0023)
    assert pre["where"] == "interpolated" and pre["global_ident"] and pre["local_ident"]
    assert pre["bracket"] == [0.0625, 0.25] and 0 < pre["tol"] <= 0.25 * 0.10 + 1e-12
    # the sizing tolerance does not depend on the observed reduction (addendum f17f23c)
    assert M.sizing_tolerance(pre) == min(0.0075, pre["tol_gain"])
    pre_big = M.comparator_preconditions((0.0625, 0.25, 1.0), [[0.20, 0.10, 0.08], [0.22, 0.11, 0.07], [0.21, 0.09, 0.08]],
                                         [[0.023, 0.022, 0.020]] * 3, 0.15, 0.40, 0.0023)
    assert M.sizing_tolerance(pre_big) == M.sizing_tolerance(pre) and pre_big["tol"] != pre["tol"]
    flat = M.comparator_preconditions((0.0625, 0.25, 1.0), [[0.20, 0.10, 0.095], [0.22, 0.09, 0.10], [0.21, 0.11, 0.09]],
                                      [[0.023, 0.022, 0.020]] * 3, 0.098, 0.25, 0.0023)
    assert flat["bracket"] == [0.25, 1.0] and not flat["local_ident"]   # dependence nearly flat between 1/4 and 1
    edge = M.comparator_preconditions((0.0625, 0.25, 1.0), [[0.20, 0.10, 0.08]] * 3, [[0.02] * 3] * 3, 0.05, 0.25,
                                      0.0023)
    assert edge["where"] == "below_grid" and not edge["local_ident"]


def test_frontier_advantage_interpolates_and_is_conservative_below_range():
    pts = [(0.10, 0.006), (0.06, 0.005), (0.05, 0.007), (0.04, 0.009)]
    fa = M.frontier_advantage(pts, 0.08, 0.004)
    assert fa["where"] == "interpolated" and abs(fa["frontier_loss"] - 0.0055) < 1e-9
    fb = M.frontier_advantage(pts, 0.02, 0.008)
    assert fb["where"] == "below_frontier_range" and abs(fb["fa"] - 0.001) < 1e-9


def test_holm():
    h = M.holm({"a": 0.01, "b": 0.04})
    assert h["a"]["reject"] and h["b"]["reject"]
    h = M.holm({"a": 0.03, "b": 0.04})
    assert not h["a"]["reject"] and not h["b"]["reject"]


# ------------------------------------------------------------------------------------------------ arms


def test_arm_budgets_and_targets():
    env = W.E1
    eps = I.gen_episodes(env, "same", 0.2, 600, 2)
    rows = T.take_rows(env, eps)
    out = {a: T.arm_rows(env, eps, rows, a, 0, "additive") for a in ("N", "RND", "GF", "SEL", "SELX", "DUP", "NSEL")}
    n_rows = {a: len(v[1]) for a, v in out.items()}
    touched = {a: len(v[2].touched) for a, v in out.items()}
    assert n_rows["SEL"] == n_rows["DUP"] > n_rows["N"] == n_rows["RND"] == n_rows["GF"]
    assert touched["SEL"] == touched["DUP"] > 0 and touched["SELX"] <= touched["SEL"]
    assert abs(touched["NSEL"] - touched["SEL"]) <= 0.1 * touched["SEL"] + 5
    Xn, yn = out["N"][0], out["N"][1]
    Xr, yr = out["RND"][0], out["RND"][1]
    nh = len(T.H_NAMES)
    assert np.array_equal(yn, yr) and np.array_equal(Xn[:, :nh], Xr[:, :nh])
    assert np.all(out["GF"][0][:, nh:] == 0)
    det_fams = [W.settle_family(r[5]) for r in rows]
    assert sum(f is not None for f in det_fams) == touched["SEL"]
    assert sum(f in ("reploc", "mixed") for f in det_fams) == touched["SELX"]
