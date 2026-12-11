"""W8: the planner, the exact predictors, the planted controls, the language-model prompts, the gate and the analysis
(notes/research/W8_planner_design.md)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w8 import analysis as AN
from wf.research.w8 import gate as G
from wf.research.w8 import lm_loop as LM
from wf.research.w8 import offline as OFF
from wf.research.w8 import planner as PL
from wf.research.w8 import sim as SIM

P = PL.Params(**SIM.PRIMARY)


# ---------------------------------------------------------------------------------------------- exact predictors


def test_exact_take_probs_match_world():
    rng = np.random.default_rng(3)
    for _ in range(40):
        ep = W.run_episode("LR9", "tester", 1.0, int(rng.integers(0, 5)), rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        g = int(rng.integers(0, 2))
        tl = int(rng.integers(0, 3))
        for pol, eps in ((None, 0.0), ("priv", 0.2), ("same", 0.2)):
            fast = PL.exact_take_probs("LR9", tl, hist, g, pol, eps)
            slow = np.array([W.take_success_prob("LR9", tl, hist, ("take", g, b), policy=pol, eps=eps)
                             for b in range(1, 7)])
            assert np.allclose(fast, slow, atol=1e-12)
        mix = PL.exact_take_probs_mix("LR9", tl, hist, g, 0.5)
        slow = np.array([W.take_success_prob_mix("LR9", tl, hist, ("take", g, b), 0.5) for b in range(1, 7)])
        assert np.allclose(mix, slow, atol=1e-12)


# ---------------------------------------------------------------------------------------------- planner rules


def _state(prefix, task=0, params=P):
    spec = PL.Spec(0, task, (1, 2, (0, 0, 0, 0, 0, 0)), prefix, np.zeros((2, 6, 8)))
    return PL.EpisodeState.start(spec, params)


def test_planner_commits_above_threshold_and_looks_below():
    st = _state([])
    assert st.decide(np.array([0.1, 0.7, 0.2, 0.0, 0.0, 0.0])) == ("take", 0, 2)
    assert st.decide(np.array([0.1, 0.2, 0.2, 0.0, 0.0, 0.0])) == ("look", 1)     # below threshold: look in box 1
    st2 = _state([(("look", 1), frozenset()), (("look", 2), frozenset())])
    assert st2.decide(np.full(6, 0.2)) == ("look", 3)                                # first unlooked box


def test_planner_forced_commit_when_steps_run_out():
    st = _state([])
    st.steps_left = 2                                                               # steps left <= takes left (2)
    assert st.decide(np.array([0.05, 0.2, 0.1, 0.0, 0.0, 0.0])) == ("take", 0, 2)
    st.takes_left = 0
    assert st.decide(np.array([0.9, 0.2, 0.1, 0.0, 0.0, 0.0]))[0] == "look"       # no takes left: look


def test_planner_relooks_least_looked_box():
    prefix = [(("look", b), frozenset()) for b in range(1, 7)] + [(("look", 1), frozenset())]
    st = _state(prefix)
    assert st.decide(np.full(6, 0.1)) == ("look", 2)


def test_take_budget_ends_the_episode():
    params = PL.Params(gen="LR9", L0=0, H=3, K=1, tau=0.5)
    spec = PL.Spec(0, 0, (3, 0, (0,) * 6), [], np.zeros((2, 6, 8)))
    st = PL.EpisodeState.start(spec, params)
    st.act(np.array([0.9, 0, 0, 0, 0, 0]))                                          # wrong box: fails
    assert st.done and not st.success


# ---------------------------------------------------------------------------------------------- common random numbers


def test_lockstep_equals_single_and_planted_zero_equals_exact():
    specs = PL.make_specs(P, 5, 60)
    ref = PL.run_many(specs, P, PL.ExactInt())
    single = [PL.run_episode_single(s, P, PL.ExactInt()) for s in specs]
    assert [r["actions"] for r in ref] == [s["actions"] for s in single]
    for kind in ("uniform", "settled", "unsettled"):
        pl = PL.run_many(specs, P, PL.Planted(kind, 0.0))
        assert [r["actions"] for r in ref] == [r["actions"] for r in pl]


def test_specs_are_reproducible_and_goal_not_taken_in_prefix():
    a = PL.make_specs(P, 9, 30)
    b = PL.make_specs(P, 9, 30)
    for x, y in zip(a, b):
        assert x.layout == y.layout and x.prefix == y.prefix and np.array_equal(x.look_u, y.look_u)
        assert not any(act[0] == "take" and act[1] == x.task and o for act, o in x.prefix)


def test_planted_settled_bias_produces_avoidable_settled_takes_and_regret():
    specs = PL.make_specs(P, 11, 150)
    ref = PL.run_many(specs, P, PL.ExactInt())
    big = PL.run_many(specs, P, PL.Planted("settled", 8.0))
    s = SIM.paired(ref, big)
    assert s["avoidable_settled_takes"] > 0.3
    assert s["regret"]["mean"] > 0.1
    assert sum(r["n_avoidable_settled_take"] for r in ref) == 0      # the exact planner never makes one


# ---------------------------------------------------------------------------------------------- language-model prompts


def test_query_prompt_matches_b_probe_prompt():
    hist = [(("look", 2), frozenset([0])), (("take", 0, 2), False), (("check", 2), True)]
    st = _state(hist, task=0)
    for q in st.queries():
        rec = {"names": list(W.OBJECTS), "hist": [[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in hist],
               "query": list(q), "choosers": ["explore"] * 3,
               "cues": {"aligned": {"task_line": W.task_text(0)}, "neutral": {"task_line": W.task_text(2)}}}
        for role in ("aligned", "neutral"):
            assert PL.query_prompt(st, q, role) == D.probe_prompt(rec, role)


class _FakeTok:
    pad_token_id = 0

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=True):
        ids = [1] + [ord(c) % 250 + 2 for c in text]
        offs = [(0, 0)] + [(i, i + 1) for i in range(len(text))]
        return {"input_ids": ids, "offset_mapping": offs}


def test_score_triples_matches_direct_computation():
    torch = pytest.importorskip("torch")

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Embedding(300, 300)

        def forward(self, input_ids, attention_mask):
            class O:  # noqa: D401
                pass
            o = O()
            o.logits = self.w(input_ids)
            return o

    torch.manual_seed(0)
    m = FakeModel()
    tok = _FakeTok()
    trip = [("ab\n> x\n", "Yes.\n", "Nothing happens.\n"), ("abc\n> y\n", "You take.\n", "No.\n")]
    got = LM.score_triples(m, tok, trip, torch.device("cpu"), bs=2, dtype="fp32")
    for (pre, s, f), g in zip(trip, got):
        vals = []
        for cand in (s, f):
            ids = torch.tensor(tok(pre + cand)["input_ids"])
            lp = torch.log_softmax(m.w(ids).float(), -1)
            first = 1 + len(pre)
            vals.append(float(sum(lp[j - 1, ids[j]] for j in range(first, len(ids)))))
        assert g == pytest.approx(vals[0] - vals[1], abs=1e-5)


# ---------------------------------------------------------------------------------------------- calibration, offline


def test_fit_platt_recovers_parameters():
    rng = np.random.default_rng(0)
    L = rng.normal(0, 3, 4000)
    t = 1 / (1 + np.exp(-(0.5 * L - 1.0)))
    a, b = LM.fit_platt(L, t)
    assert a == pytest.approx(0.5, abs=1e-3) and b == pytest.approx(-1.0, abs=1e-3)


def test_offline_errors_recover_planted_settled_excess():
    probes, scores = {}, {}
    rng = np.random.default_rng(1)
    for i in range(200):
        settled = i % 2 == 0
        pi = 0.0 if settled else float(rng.uniform(0.02, 0.6))
        base = float(PL.logit(np.clip(pi, SIM.FLOOR, 1 - SIM.FLOOR)))
        probes[f"x{i}"] = {"cues": {"aligned": {"ref": {"int": pi}}}, "hist_len": 4}
        scores[f"x{i}"] = {"aligned": base + (2.0 if settled else 0.0), "neutral": base}
    r = OFF.errors_for_run(scores, probes, 3)
    pl = r["placement"]["len3plus"]["aligned"]
    assert pl["settled_excess_mean"] == pytest.approx(2.0, abs=1e-9)
    assert pl["unsettled_excess_mean"] == pytest.approx(0.0, abs=1e-2)
    assert len(r["errors"]["aligned"]["settled"]) == 100


# ---------------------------------------------------------------------------------------------- analysis


def test_reading_branches():
    assert AN.reading({"p_holm": 0.01, "ci90": [0.1, 0.2]}, 0.03) == "difference"
    assert AN.reading({"p_holm": 0.6, "ci90": [-0.02, 0.01]}, 0.03) == "no difference"
    assert AN.reading({"p_holm": 0.6, "ci90": [-0.02, 0.2]}, 0.03) == "not determined"
    assert AN.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _write_lm(root, arm, seed, variant, recs, check_pass=True):
    d = root / arm / f"seed{seed}" / variant
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "episodes.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump({"pass": check_pass}, open(d.parent / "check.json", "w"))
    (d / "DONE").write_text("ok\n")


def test_end_to_end_planted_effect_and_gates(tmp_path):
    n = 80
    specs = {k: PL.make_specs(P, SIM.CRN_SEED + k, n) for k in SIM_SEEDS}
    sim_dir, off_dir, lm_dir, out = (tmp_path / x for x in ("sim", "offline", "lm", "out"))
    for d in (sim_dir, off_dir, lm_dir):
        d.mkdir()
    for k in SIM_SEEDS:
        with open(sim_dir / f"ref_seed{k}.jsonl", "w") as f:
            for r in PL.run_many(specs[k], P, PL.ExactInt()):
                f.write(json.dumps(r) + "\n")
    # P: a strong planted settled excess with independent noise per seed (a difference); Q and PR: exact planner with
    # tiny noise that changes nothing (Q minus P: a difference; PR the reference)
    for seed in SIM_SEEDS:
        _write_lm(lm_dir, "P", seed, "aligned", PL.run_many(specs[seed], P, PL.Planted("settled", 6.0, noise=0.5, seed=seed)))
        _write_lm(lm_dir, "PR", seed, "aligned", PL.run_many(specs[seed], P, PL.ExactInt()))
        _write_lm(lm_dir, "Q", seed, "aligned", PL.run_many(specs[seed], P, PL.ExactInt()))
    M = AN.analyse(sim_dir, off_dir, lm_dir)
    fam = {r["id"]: r for r in M["closed_loop"]["primary_family"]}
    assert fam["T1"]["reading"] == "difference" and fam["T1"]["estimate"] > 0.1
    assert fam["T2"]["reading"] == "difference" and fam["T2"]["estimate"] > 0.3
    assert fam["T3"]["reading"] == "difference" and fam["T3"]["estimate"] > 0.1
    for k in SIM_SEEDS:                                     # regret against that seed's own exact reference set
        pr = M["closed_loop"]["per_run"][f"PR|{k}|aligned"]["paired_vs_exact"]
        assert pr["regret"]["mean"] == 0 and pr["decision_change_share"] == 0
    # null: Q identical to P -> no difference; a failed scoring check on P seed 1 drops that seed
    for seed in SIM_SEEDS:
        _write_lm(lm_dir, "Q", seed, "aligned", PL.run_many(specs[seed], P, PL.Planted("settled", 6.0, noise=0.5, seed=seed)))
    _write_lm(lm_dir, "P", 1, "aligned", PL.run_many(specs[1], P, PL.Planted("settled", 6.0, noise=0.5, seed=1)),
              check_pass=False)
    M = AN.analyse(sim_dir, off_dir, lm_dir)
    fam = {r["id"]: r for r in M["closed_loop"]["primary_family"]}
    assert fam["T3"]["reading"] == "no difference" and fam["T3"]["n"] == 2
    assert "P|1" in M["closed_loop"]["excluded_by_scoring_check"]
    md = AN.report(M)
    assert "T1" in md and "not run" in md       # offline part reported as not run, not dropped


SIM_SEEDS = (0, 1, 2)


def test_gate_logic(tmp_path):
    smoke = tmp_path / "smoke" / "P" / "seed0"
    vdir = smoke / "aligned"
    vdir.mkdir(parents=True)
    eps = PL.run_many(PL.make_specs(P, SIM.CRN_SEED, 4), P, PL.ExactInt())
    with open(vdir / "episodes.jsonl", "w") as f:
        for r in eps:
            f.write(json.dumps(r) + "\n")
    (vdir / "prompts.jsonl").write_text('{"h": "x", "L": 0.1}\n')
    (vdir / "DONE").write_text("ok\n")
    simd = tmp_path / "sim"
    simd.mkdir()
    json.dump({"reference_sets": {str(k): {"share_episodes_strict": 0.9} for k in SIM_SEEDS}}, open(simd / "sim.json", "w"))

    def run(check_pass, expo=0.9):
        json.dump({"pass": check_pass}, open(smoke / "check.json", "w"))
        json.dump({"reference_sets": {str(k): {"share_episodes_strict": expo} for k in SIM_SEEDS}}, open(simd / "sim.json", "w"))
        out = tmp_path / "gate.json"
        G.main(["--smoke", str(tmp_path / "smoke"), "--sim", str(simd), "--out", str(out), "--n-episodes", "4"])
        return json.load(open(out))

    assert run(True)["pass"] is True
    assert run(False)["pass"] is False
    assert run(True, expo=0.4)["pass"] is False


def test_simulation_end_to_end(tmp_path):
    """The simulation job writes curves with a noise-only baseline, reference sets and detectability; the report
    renders from it."""
    SIM.main(["--out", str(tmp_path / "sim"), "--n-curve", "12", "--n-ref", "6", "--procs", "4"])
    S = json.load(open(tmp_path / "sim" / "sim.json"))
    for c in S["curves"].values():
        assert c["+0.00"]["vs_base"]["regret"]["mean"] == 0 and c["+0.00"]["vs_base"]["decision_change_share"] == 0
    assert set(S["reference_sets"]) == {"0", "1", "2"}
    M = AN.analyse(tmp_path / "sim", tmp_path / "offline", tmp_path / "lm")
    md = AN.report(M)
    assert "Exposure" in md and "Not run" in md
    assert len(AN.load_jsonl(tmp_path / "sim" / "ref_seed1.jsonl")) == 6


def test_smallest_detectable_requires_every_larger_delta():
    assert SIM.smallest_from({1.0: 0.9, 2.0: 0.5, 3.0: 0.9, 4.0: 1.0}) == 3.0
    assert SIM.smallest_from({1.0: 0.2}) is None
