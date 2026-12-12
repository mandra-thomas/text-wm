"""W8c: observation distributions, the value-of-information planner, predictors, the language-model and symbolic
scorers, episode sets, the gate's lockstep check and the analysis readings (notes/research/W8c_design.md)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w8 import planner as PL
from wf.research.w8c import analysis as AN
from wf.research.w8c import core as C
from wf.research.w8c import lm as LMc
from wf.research.w8c import sim as SIM
from wf.research.w8c import sym as SY

PV = C.params(C.VOI_CONFIG, "LR9")
PW = C.params(C.W8_CONFIG, "LR9")


def _hist(*steps):
    return C.freeze_hist(steps)


# ---------------------------------------------------------------------------------------------- exact distributions


def test_obs_dist_sums_to_one_and_matches_w8_take_probs():
    rng = np.random.default_rng(0)
    for spec in PL.make_specs(PV, 11, 40):
        h = C.freeze_hist(spec.prefix)
        g = spec.task
        for tl in (g, 2):
            for a in C.planner_actions(g):
                d = C.obs_dist("LR9", tl, h, a)
                assert d.sum() == pytest.approx(1.0, abs=1e-12)
            et = PL.exact_take_probs("LR9", tl, list(h), g)
            got = [C.obs_dist("LR9", tl, h, ("take", g, b))[0] for b in range(1, 7)]
            assert np.allclose(got, et, atol=1e-12)
    del rng


def test_observational_takes_match_b_and_dr_references():
    from wf.research.dr import family as F
    for spec in PL.make_specs(PV, 12, 15):
        h, g = C.freeze_hist(spec.prefix), spec.task
        want = PL.exact_take_probs("LR9", g, list(h), g, "priv", 0.2)
        got = [C.obs_dist("LR9", g, h, ("take", g, b), ("B", "priv", 0.2))[0] for b in range(1, 7)]
        assert np.allclose(got, want, atol=1e-12)
    for spec in PL.make_specs(C.params(C.VOI_CONFIG, "LR1"), 13, 10):
        h, g = C.freeze_hist(spec.prefix), spec.task
        for arm in ("rm1", "rp1"):
            for b in range(1, 7):
                q = ("take", g, b)
                assert C.obs_dist("LR1", g, h, q, ("DR", arm))[0] == pytest.approx(F.data_success_prob(arm, g, list(h), q),
                                                                                      abs=1e-12)


def test_look_and_check_distributions_match_realised_rates():
    """Exact interventional outcome distributions against simulated frequencies, given the task line (the generator
    and the look noise of the world)."""
    rng = np.random.default_rng(5)
    hist = _hist((("look", 2), frozenset()), (("check", 3), False))
    g = 0
    n, cnt_l, cnt_c = 60000, np.zeros(4), np.zeros(2)
    kept = 0
    for _ in range(n):
        lay = W.sample_layout("LR9", g, rng)
        carried: set = set()
        o1 = W.step(lay, carried, ("look", 2), rng)
        o2 = W.step(lay, carried, ("check", 3), rng)
        if o1 != frozenset() or o2 is not False:
            continue
        kept += 1
        o = W.step(lay, carried, ("look", 3), rng)
        cnt_l[C.LOOK_OUTCOMES.index(o)] += 1
        cnt_c[0 if W.step(lay, carried, ("check", 5), rng) else 1] += 1
    assert np.allclose(cnt_l / kept, C.obs_dist("LR9", g, hist, ("look", 3)), atol=0.012)
    assert np.allclose(cnt_c / kept, C.obs_dist("LR9", g, hist, ("check", 5)), atol=0.012)


# ---------------------------------------------------------------------------------------------- the VOI planner


def _independent_value(gen, g, hist):
    """Bayes-optimal value for two steps and one take, by sums over hidden states (not using obs_dist or q_values)."""
    w = W.posterior_weights(gen, g, list(hist))
    w = w / w.sum()
    know = W.Know()
    for a, o in hist:
        know.update(a, o)
    carried = frozenset(know.carried)
    succ = [W._obs_lik(("take", g, b), True, carried) for b in range(1, 7)]
    best = max(float((w * s).sum()) for s in succ)                       # take now
    for a in C.planner_actions(g):
        if a[0] == "take":
            continue
        v = 0.0
        for o in C.outcomes(a):
            joint = w * W._obs_lik(a, o, carried)
            v += max(float((joint * s).sum()) for s in succ)              # then the best take given what was seen
        best = max(best, v)
    return best


def test_voi_with_exact_predictions_is_bayes_optimal():
    pred = C.Cached(C.Exact("LR9"))
    for spec in PL.make_specs(PV, 21, 25):
        st = PL.EpisodeState.start(spec, PV)
        h = C.freeze_hist(st.hist)
        qv = C.q_values(pred, st.goal, h, st.steps_left, st.takes_left)
        assert max(q for _, q in qv) == pytest.approx(_independent_value("LR9", st.goal, h), abs=1e-10)


def test_voi_mean_value_equals_realised_success_and_beats_threshold():
    specs = PL.make_specs(PV, 22, 600)
    v = C.run(specs, PV, C.Cached(C.Exact("LR9")), "voi", diagnostics=False)
    t = C.run(specs, PV, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)
    xv, xt = np.mean([r["xsuccess"] for r in v]), np.mean([r["xsuccess"] for r in t])
    assert xv >= xt - 1e-9
    sv = np.mean([r["success"] for r in v])
    assert abs(sv - xv) < 3 * np.sqrt(xv * (1 - xv) / len(specs))


def test_voi_lockstep_equals_single_and_threshold_equals_w8():
    from wf.research.w8c import gate as G
    assert G.lockstep_ok()["ok"]
    sw = PL.make_specs(PW, 23, 60)
    for d in (0.0, 2.0):
        mine = C.run(sw, PW, C.Cached(C.Planted("LR9", "settled", d, 0.02, 0.0)), "thr", diagnostics=False)
        w8 = PL.run_many(sw, PW, PL.Planted("settled", d, 0.02, 0.0))
        assert [r["actions"] for r in mine] == [r["actions"] for r in w8]
        assert [r["n_strict_settled_take"] for r in mine] == [r["n_strict_settled_take"] for r in w8]


def test_planted_zero_reproduces_oracle_decisions_for_both_planners():
    specs = PL.make_specs(PV, 24, 150)
    for pl in ("voi", "thr"):
        a = C.run(specs, PV, C.Cached(C.Exact("LR9")), pl, diagnostics=False)
        b = C.run(specs, PV, C.Cached(C.Planted("LR9", "uniform", 0.0, 0.02, 0.0)), pl, diagnostics=False)
        assert [r["actions"] for r in a] == [r["actions"] for r in b]


def test_planted_settled_bias_makes_the_voi_planner_take_settled_boxes():
    specs = PL.make_specs(PV, 25, 400)
    base = C.run(specs, PV, C.Cached(C.Planted("LR9", "settled", 0.0, 0.02, 0.0)), "voi", diagnostics=False)
    big = C.run(specs, PV, C.Cached(C.Planted("LR9", "settled", 4.0, 0.02, 0.0)), "voi", diagnostics=False)
    assert sum(r["n_strict_settled_take"] for r in big) > sum(r["n_strict_settled_take"] for r in base) + 10
    assert np.mean([r["xsuccess"] for r in big]) < np.mean([r["xsuccess"] for r in base]) - 0.02


def test_goal_free_exact_planner_chooses_as_the_oracle():
    """The task line scales every goal-success term by one factor, so no success-maximising planner changes its choice
    (design section 3): the goal-free control is a premise check."""
    specs = PL.make_specs(PV, 26, 200)
    for pl in ("voi", "thr"):
        a = C.run(specs, PV, C.Cached(C.Exact("LR9")), pl, diagnostics=False)
        b = C.run(specs, PV, C.Cached(C.Exact("LR9", "neutral")), pl, diagnostics=False)
        assert [r["actions"] for r in a] == [r["actions"] for r in b]


def test_cached_views_share_scores_and_identity_transform_is_raw():
    base = C.Cached(C.Exact("LR9"))
    v = base.view(lambda L: L)
    keys = [(0, (), ("take", 0, b)) for b in range(1, 7)]
    assert np.allclose([d[0] for d in base.get(keys)], [d[0] for d in v.get(keys)], atol=1e-9)
    assert base.n_scored == 6 and v.n_scored == 6          # one shared count (review I11.1)
    up = base.view(lambda L: L + 1.0)
    assert all(a[0] > b[0] for a, b in zip(up.get(keys), base.get(keys)))


def test_tie_break_prefers_take_then_look_then_check():
    qv = [(("check", 1), 0.5), (("look", 2), 0.5), (("take", 0, 3), 0.5), (("take", 0, 1), 0.4)]
    assert C.choose(qv) == ("take", 0, 3)
    assert C.choose(qv[:2]) == ("look", 2)


# ---------------------------------------------------------------------------------------------- scorers


def test_lm_prompt_matches_w8_query_prompt_and_b_render():
    spec = PL.make_specs(PV, 31, 1)[0]
    st = PL.EpisodeState.start(spec, PV)
    h = C.freeze_hist(st.hist)
    for role in ("aligned", "neutral"):
        for q in st.queries():
            pre, reps = LMc.prompt(st.goal, h, q, role)
            w8pre, s, f = PL.query_prompt(st, q, role)
            assert pre == w8pre and reps == [s, f]
        pre, reps = LMc.prompt(st.goal, h, ("look", 4), role)
        assert reps == ["Box 4 looks empty.\n", "In box 4 you see a key.\n", "In box 4 you see a coin.\n",
                        "In box 4 you see a key and a coin.\n"]


class _FakeTok:
    pad_token_id = 0

    def __call__(self, texts, return_offsets_mapping=True, add_special_tokens=True):
        return {"input_ids": [[1] + [ord(c) % 250 + 2 for c in t] for t in texts],
                "offset_mapping": [[(0, 0)] + [(i, i + 1) for i in range(len(t))] for t in texts]}


def test_score_pairs_matches_w8_score_triples():
    torch = pytest.importorskip("torch")
    from wf.research.w8 import lm_loop as W8LM

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Embedding(300, 300)

        def forward(self, input_ids, attention_mask, logits_to_keep=None):
            h = torch.cumsum(self.w(input_ids) * attention_mask.unsqueeze(-1), 1)
            return type("O", (), {"logits": h if logits_to_keep is None else h[:, logits_to_keep]})()

    torch.manual_seed(0)
    m, tok = FakeModel(), _FakeTok()
    trip = [("ab\n> x\n", "Yes.\n", "Nothing happens.\n"), ("abc, longer prefix\n> y\n", "You take.\n", "No.\n")]
    want = W8LM.score_triples(m, tok, trip, torch.device("cpu"), bs=2, dtype="fp32")
    for bs in (1, 3, 8):
        lp = LMc.score_pairs(m, tok, [(p, r) for p, s, f in trip for r in (s, f)], torch.device("cpu"), bs=bs, dtype="fp32")
        assert np.allclose([lp[0] - lp[1], lp[2] - lp[3]], want, atol=1e-3)
    pred = LMc.LMPredictor(m, tok, torch.device("cpu"), "fp32", "aligned", bs=4)
    d = pred.dists([(0, (), ("look", 1)), (0, (), ("take", 0, 2))])
    assert len(d[0]) == 4 and len(d[1]) == 2 and all(x.sum() == pytest.approx(1.0) for x in d)


def test_sym_predictor_take_matches_w6_score_and_outcome_tokens():
    torch = pytest.importorskip("torch")
    from wf.research.w6 import data as D6
    from wf.research.w6 import run as W6R
    from wf.research.w6.model import TinyGPT
    torch.manual_seed(3)
    n_layer, d, h = W6R.CONFIGS["ref"]
    m = TinyGPT(D6.VOCAB["sym"], n_layer, d, h, W6R.MAX_LEN["sym"]).eval()
    hist = [(("look", 2), frozenset([0])), (("take", 0, 2), False)]
    rec = {"probe_id": "x", "hist": [[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in hist],
           "query": ["take", 0, 2], "names": list(W.OBJECTS), "wording": "find the {}",
           "cues": {"aligned": {"task": 0}, "other": {"task": 1}, "neutral": {"task": 2}}}
    rows = W6R.score(m, [rec], "sym")
    L = {r["role"]: r["L_full"] for r in rows}
    for role in ("aligned", "neutral"):
        p = SY.SymPredictor(m, role).dists([(0, C.freeze_hist(hist), ("take", 0, 2))])[0]
        assert p[0] == pytest.approx(1 / (1 + np.exp(-L[role])), abs=1e-5)
    assert SY.outcome_tokens(("look", 3)) == [D6.SYM_OBS0 + i for i in range(4)]
    assert SY.outcome_tokens(("check", 3)) == [D6.SYM_OBS0 + 6, D6.SYM_OBS0 + 7]


# ---------------------------------------------------------------------------------------------- episode sets


def test_episode_sets_are_new_and_distinct():
    used = {2026, 2027, 2028, 2029, 3027, 3028, 3029}
    seeds = set()
    for (plat, cfg), base in SY.EPISODE_BASE.items():
        for s in SIM.SEEDS[plat]:
            seeds.add((cfg, base + s))
    flat = [x for _, x in seeds]
    assert not used & set(flat)
    assert len(set(flat)) == len(flat)                     # no two platforms or configurations share a seed
    assert not set(SIM.DESIGN_SEED.values()) & set(flat)
    a = PL.make_specs(PV, SY.EPISODE_BASE[("b2", "voi")] + 3, 50)
    b = PL.make_specs(PV, 3027, 50)
    assert not {PL.spec_hash(s, PV) for s in a} & {PL.spec_hash(s, PV) for s in b}


def test_repro_compare():
    old = {("a", "aligned"): 1.0, ("b", "aligned"): -2.0, ("c", "aligned"): 0.5}
    assert SY.repro_compare(dict(old), old)["exact"]
    m = SY.repro_compare({k: v + 0.5 for k, v in old.items()}, old)
    assert not m["exact"] and not m["within_tol"]


# ---------------------------------------------------------------------------------------------- analysis


def _rec(spec, xs, actions, first_kind="take"):
    return {"spec": spec, "xsuccess": xs, "success": int(xs > 0.5), "actions": actions, "n_strict_settled_take": 0,
            "first_kind": first_kind, "n_look": 0, "n_check": 0, "diag": None}


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _fake_root(tmp: Path, lc: dict, n=60, seeds_lm=AN.B2_SEEDS, seeds_dr=AN.DR_SEEDS, noise=0.02):
    """Synthetic outputs with planted line costs. lc: (platform, arm, unit) -> line cost in points, per seed shifted by
    seed-level noise."""
    rng = np.random.default_rng(1)
    head = "deadbeef"
    for plat, seeds in (("b2", seeds_lm), ("dr", seeds_dr)):
        for s in seeds:
            for uname, (pl, cfg) in AN.UNITS.items():
                ref = [_rec(f"{plat}{s}{cfg}{i}", 0.5, [["take", 0, 1]]) for i in range(n)]
                _write(AN.oracle_file(tmp, plat, s, "oracle", pl, cfg), ref)
    for (plat, arm, unit), mu in lc.items():
        pl, cfg = AN.UNITS[unit]
        for s in (seeds_lm if plat == "b2" else seeds_dr):
            eff = mu / 100 + rng.normal(0, noise)
            w = [_rec(f"{plat}{s}{cfg}{i}", 0.5 - eff, [["take", 0, 1]]) for i in range(n)]
            nn = [_rec(f"{plat}{s}{cfg}{i}", 0.5, [["look", 1], ["take", 0, 2]] if i % 2 else [["take", 0, 1]],
                       "look" if i % 2 else "take") for i in range(n)]
            if plat == "b2":
                d = tmp / "lm" / arm / f"seed{s}" / cfg
                _write(d / f"aligned_raw_{pl}.jsonl.gz", w)
                _write(d / f"neutral_raw_{pl}.jsonl.gz", nn)
                (d / "DONE").write_text(json.dumps({"commit": head, "n": n}))
                (tmp / "lm" / arm / f"seed{s}" / "check.json").write_text(json.dumps(
                    {"scoring": {"pass": True}, "observation": {"competent": True}, "commit": head}))
            else:
                d = tmp / "sym" / plat / arm / f"seed{s}"
                _write(d / f"aligned_raw_{pl}_{cfg}.jsonl.gz", w)
                _write(d / f"neutral_raw_{pl}_{cfg}.jsonl.gz", nn)
                (d / "DONE").write_text(json.dumps({"commit": head}))
    return head


def _all(lm_p, lm_pr, dr):
    lc = {}
    for unit in AN.UNITS:
        lc[("b2", "P", unit)] = lm_p[unit]
        lc[("b2", "PR", unit)] = lm_pr[unit]
        for arm, v in dr.items():
            lc[("dr", arm, unit)] = v
    return lc


def test_analysis_recovers_planted_line_costs_and_every_reading(tmp_path):
    lc = _all({"thr_w8": 6.0, "voi": 0.3, "thr_voi": 5.0}, {"thr_w8": 0.2, "voi": 0.0, "thr_voi": 0.1},
              {"rm1": 4.0, "rmh": 2.0, "r0": 0.0, "rph": -0.2, "rp1": 0.1})
    head = _fake_root(tmp_path, lc, noise=0.01)
    M = AN.analyse(tmp_path, head, None)
    T = M["primary"]
    assert T["O1"]["estimate"] == pytest.approx(5.8, abs=0.5) and T["O1"]["reading"] == "difference (positive); attributable"
    assert T["O1"]["n"] == 11                                  # PR seed 8 (B2's dynamics check) is not in the primary
    assert T["O1"]["replicates"]
    assert T["O2"]["reading"].endswith("no difference")
    assert T["O3"]["reading"].startswith("difference (positive)") and T["O3"]["estimate"] == pytest.approx(4.7, abs=0.5)
    assert M["secondary"]["O1_all_seeds"]["n"] == 12
    assert T["Dminus"]["reading"].endswith("difference (positive)")
    assert T["Dplus"]["reading"].endswith("no difference")
    assert "W8c automatic report" in AN.report(M)


def test_analysis_not_determined_not_computed_and_not_interpretable(tmp_path):
    lc = _all({"thr_w8": 0.5, "voi": 1.0, "thr_voi": 1.0}, {"thr_w8": 0.0, "voi": 0.0, "thr_voi": 0.0},
              {"rm1": -8.0, "rmh": 0.0, "r0": 0.0, "rph": 0.0, "rp1": 1.0})
    head = _fake_root(tmp_path, lc, seeds_lm=AN.B2_SEEDS[:6], noise=0.03)
    M = AN.analyse(tmp_path, head, None)
    T = M["primary"]
    assert T["O1"]["reading"] == "not computed" and T["O2"]["reading"] == "not computed"
    assert T["Dminus"]["reading"].endswith("difference (negative)")
    # noisy DR seeds with a small mean give an interval wider than the margin
    lc2 = _all({"thr_w8": 0.1, "voi": 0.0, "thr_voi": 0.0}, {"thr_w8": 0.0, "voi": 0.0, "thr_voi": 0.0},
               {"rm1": 1.0, "rmh": 0.0, "r0": 0.0, "rph": 0.0, "rp1": 1.0})
    d2 = tmp_path / "b"
    head = _fake_root(d2, lc2, noise=0.12)
    M2 = AN.analyse(d2, head, None)
    assert M2["primary"]["Dplus"]["reading"].endswith("not determined")
    assert "not interpretable" in M2["primary"]["O1"]["reading"]


def test_analysis_drops_runs_on_other_episodes(tmp_path):
    lc = _all({"thr_w8": 6.0, "voi": 0.0, "thr_voi": 0.0}, {"thr_w8": 0.0, "voi": 0.0, "thr_voi": 0.0},
              {"rm1": 0.0, "rmh": 0.0, "r0": 0.0, "rph": 0.0, "rp1": 0.0})
    head = _fake_root(tmp_path, lc)
    f = tmp_path / "lm" / "P" / "seed3" / "w8" / "aligned_raw_thr.jsonl.gz"
    rows = [json.loads(l) for l in gzip.open(f, "rt")]
    rows[0]["spec"] = "other"
    _write(f, rows)
    M = AN.analyse(tmp_path, head, None)
    assert any("P seed 3 thr_w8" in p for p in M["problems"])
    assert M["primary"]["O1"]["n"] == 10


def test_first_divergence_kinds():
    assert AN.first_divergence_kind([["take", 0, 1]], [["look", 1], ["take", 0, 2]]) == "earlier take"
    assert AN.first_divergence_kind([["look", 1], ["take", 0, 2]], [["take", 0, 1]]) == "later take"
    assert AN.first_divergence_kind([["take", 0, 2]], [["take", 0, 1]]) == "other box"
    assert AN.first_divergence_kind([["take", 0, 1]], [["take", 0, 1]]) is None


def test_hybrids_of_an_exact_model_are_exact_and_level_hybrid_carries_a_shift():
    specs = PL.make_specs(PV, 41, 60)
    ex = C.Cached(C.Exact("LR9"))
    ref = C.run(specs, PV, C.Cached(C.Exact("LR9")), "voi", diagnostics=False)
    for mode in C.HYBRID_MODES:
        h = C.run(specs, PV, C.Cached(C.Hybrid(ex, "LR9", mode)), "voi", diagnostics=False)
        assert [r["actions"] for r in h] == [r["actions"] for r in ref], mode
    pl = C.Cached(C.Planted("LR9", "unsettled", 1.5, 0.02, 0.0))
    hyb = C.Hybrid(pl, "LR9", "pattern")
    g, hst = specs[0].task, C.freeze_hist(specs[0].prefix)
    assert hyb._excess(g, hst) == pytest.approx(1.5, abs=2e-3) or hyb._excess(g, hst) == 0.0
    keys = [(g, hst, ("take", g, b)) for b in range(1, 7)]
    lv = C.Hybrid(pl, "LR9", "level").dists(keys)
    assert np.allclose([d[0] for d in lv], [d[0] for d in pl.get(keys)], atol=1e-3) or hyb._excess(g, hst) == 0.0


def test_role_matched_diagnostics_have_no_error_for_exact_predictors():
    specs = PL.make_specs(PV, 42, 80)
    for role in ("aligned", "neutral"):
        recs = C.run(specs, PV, C.Cached(C.Exact("LR9", role)), "voi")
        pe = AN.pred_error(recs)
        assert abs(pe["open_logodds_error"]) < 1e-6 and abs(pe["look_goal_p_error"]) < 1e-9
    recs = C.run(specs, PV, C.Cached(C.Exact("LR9", "neutral")), "voi")
    assert AN.pred_error(recs, "aligned")["open_logodds_error"] < -0.3       # the legitimate prior difference


def test_partial_learner_endpoints():
    keys = [(s.task, C.freeze_hist(s.prefix), ("look", 2)) for s in PL.make_specs(PV, 43, 5)]
    e = C.Exact("LR9").dists(keys)
    l = C.Exact("LR9", "aligned", ("B", "priv", 0.2)).dists(keys)
    p0 = SIM.Partial(C.Exact("LR9", "aligned", ("B", "priv", 0.2)), 0.0, "LR9").dists(keys)
    p1 = SIM.Partial(C.Exact("LR9", "aligned", ("B", "priv", 0.2)), 1.0, "LR9").dists(keys)
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(p0, e))
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(p1, l))


def test_stop_time_writes_not_run_without_crashing(tmp_path):
    r = LMc.Runner.__new__(LMc.Runner)
    r.a = type("A", (), {"n_voi": 5, "n_w8": 5, "stop_at": 1.0})()
    r.out, r.commit = tmp_path, "0" * 40
    r.run("P", 3, "voi", {})
    assert json.loads((tmp_path / "P" / "seed3" / "voi" / "NOT_RUN.json").read_text())["reason"].startswith("stop time")


def test_sign_flip_p():
    assert AN.sign_flip_p([1.0, 2.0, 3.0, 1.5, 2.5, 1.2]) == pytest.approx(2 / 64)
    assert AN.sign_flip_p([1.0, -1.0]) == 1.0


def test_looks_hybrid_and_partial_learner_survive_impossible_histories():
    """A predictor that puts mass on impossible look reports (here a perfect learner of P's data mixed with noise) must
    not crash the exact parts of a hybrid or of a partial learner."""
    specs = PL.make_specs(PV, 44, 40)
    model = C.Cached(C.Exact("LR9", "aligned", ("B", "priv", 0.2)))
    for mode in C.HYBRID_MODES:
        C.run(specs, PV, C.Cached(C.Hybrid(model, "LR9", mode)), "voi", diagnostics=False)
    part = SIM.Partial(C.Exact("LR9", "aligned", ("B", "priv", 0.2)), 0.5, "LR9")
    C.run(specs, PV, C.Cached(part), "voi", diagnostics=False)


def test_analysis_survives_a_failed_dr_model_and_labels_threshold_decomposition(tmp_path):
    M = {"x": 1}
    dist = {"rp1|0": {"error": "boom"}, "rp1|1": {"repro_exact": True, "repro_within_tol": True, "learned_dynamics": True}}
    assert AN.bridge({}, dist) == {}
    rows = {("P", s, "thr_voi"): {"line_cost": 6.0, "hybrids": {m: {"line_cost": v, "cost_with": 0.0} for m, v in
                                                                 (("takes", 6.0), ("looks", 0.0), ("pattern", 0.0), ("level", 6.0))}}
            for s in AN.B2_SEEDS}
    r = AN.decomposition(rows, "P", "thr_voi", AN.B2_SEEDS, "difference (positive)")
    assert "cannot tell them apart" in r["reading"] and "IIh" not in r["reading"]
    rows_v = {("P", s, "voi"): v for (a, s, u), v in rows.items()}
    assert "IIh" in AN.decomposition(rows_v, "P", "voi", AN.B2_SEEDS, "difference (positive)")["reading"]
    assert AN.decomposition(rows_v, "P", "voi", AN.B2_SEEDS,
                            "difference (positive, within the margin: negligible)")["reading"] == "no line cost to decompose"
    del M
