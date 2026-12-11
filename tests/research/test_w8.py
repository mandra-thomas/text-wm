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
        assert PL.spec_hash(x, P) == PL.spec_hash(y, P) and np.array_equal(x.look_u, y.look_u)
        assert not any(act[0] == "take" and act[1] == x.task and o for act, o in x.prefix)
    other = PL.Params(**dict(SIM.PRIMARY, L0=0))
    assert PL.spec_hash(a[0], P) != PL.spec_hash(a[1], P) and PL.spec_hash(a[0], P) != PL.spec_hash(a[0], other)


def test_exact_probabilities_match_realised_rates():
    """The exact probabilities are true for these episodes: the summed probability at the first decision matches how
    often the goal can be taken, and expected success matches realised success (within 4 standard errors)."""
    specs = PL.make_specs(P, 21, 4000)
    tot, real = [], []
    for s in specs:
        st = PL.EpisodeState.start(s, P)
        tot.append(PL.exact_take_probs("LR9", s.task, st.hist, s.task).sum())
        loc = s.layout[s.task]
        real.append(float(loc > 0 and s.layout[2][loc - 1] == 0))
    d = np.array(tot) - np.array(real)
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d))
    r = PL.run_many(specs, P, PL.ExactObs("P"))
    d = np.array([x["xsuccess"] - x["success"] for x in r])
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d))


def test_planted_settled_bias_produces_avoidable_settled_takes_and_regret():
    specs = PL.make_specs(P, 11, 150)
    ref = PL.run_many(specs, P, PL.ExactInt())
    big = PL.run_many(specs, P, PL.Planted("settled", 8.0))
    s = SIM.paired(ref, big)
    assert s["strict_settled_takes"] > 0.3
    assert s["cost"]["mean"] > 0.1 and s["regret"]["mean"] > 0.1
    other = PL.run_many(PL.make_specs(P, 12, 150), P, PL.ExactInt())
    with pytest.raises(ValueError):                                    # never pair different episodes
        SIM.paired(ref, other)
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

    def __call__(self, texts, return_offsets_mapping=True, add_special_tokens=True):
        return {"input_ids": [[1] + [ord(c) % 250 + 2 for c in t] for t in texts],
                "offset_mapping": [[(0, 0)] + [(i, i + 1) for i in range(len(t))] for t in texts]}


def test_score_triples_matches_direct_computation():
    """Against a causal model whose logits depend on every earlier token, one sequence at a time."""
    torch = pytest.importorskip("torch")

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Embedding(300, 300)

        def forward(self, input_ids, attention_mask, logits_to_keep=None):
            h = torch.cumsum(self.w(input_ids) * attention_mask.unsqueeze(-1), 1)
            return type("O", (), {"logits": h if logits_to_keep is None else h[:, logits_to_keep]})()

    torch.manual_seed(0)
    m, tok = FakeModel(), _FakeTok()
    trip = [("ab\n> x\n", "Yes.\n", "Nothing happens.\n"), ("abc, longer prefix\n> y\n", "You take.\n", "No.\n"),
            ("q\n", "A\n", "Bcd\n")]
    for bs in (1, 2, 8):
        got = LM.score_triples(m, tok, trip, torch.device("cpu"), bs=bs, dtype="fp32")
        for (pre, s, f), g in zip(trip, got):
            vals = []
            for cand in (s, f):
                ids = torch.tensor([tok([pre + cand])["input_ids"][0]])
                lp = torch.log_softmax(m(ids, torch.ones_like(ids)).logits[0].float(), -1)
                first = 1 + len(pre)
                vals.append(float(sum(lp[j - 1, ids[0, j]] for j in range(first, ids.shape[1]))))
            assert g == pytest.approx(vals[0] - vals[1], abs=1e-3)


# ---------------------------------------------------------------------------------------------- calibration, offline


@pytest.mark.parametrize("a,b", [(0.5, -1.0), (0.5, -2.0), (1.0, -2.5), (0.25, 0.0), (1.0, -2.0)])
def test_fit_platt_recovers_parameters(a, b):
    L = np.linspace(-8, 8, 1200)
    got = LM.fit_platt(L, 1 / (1 + np.exp(-(a * L + b))))
    assert got == pytest.approx((a, b), abs=1e-3)


def test_fit_platt_refuses_a_reversed_ranking():
    L = np.linspace(-8, 8, 1200)
    with pytest.raises(RuntimeError):
        LM.fit_platt(L, 1 / (1 + np.exp(L)))


def test_offline_errors_recover_planted_excess_and_drop_carried():
    probes, scores = {}, {}
    rng = np.random.default_rng(1)
    for i in range(240):
        kind = ("retry", None, "carried")[i % 3]
        pi = 0.0 if kind else float(rng.uniform(0.02, 0.6))
        base = float(PL.logit(np.clip(pi, SIM.FLOOR, 1 - SIM.FLOOR)))
        probes[f"x{i}"] = {"cues": {"aligned": {"ref": {"int": pi}}}, "hist_len": 4, "settle_type": kind}
        scores[f"x{i}"] = {"aligned": base + {"retry": 2.0, "carried": -9.0, None: 0.0}[kind], "neutral": base}
    r = OFF.errors_for_run(scores, probes)
    pl = r["placement"]["aligned"]
    assert pl["settled_excess_floor_2pct"] == pytest.approx(2.0, abs=1e-2)
    assert pl["unsettled_excess_mean"] == pytest.approx(0.0, abs=1e-2)
    assert r["settled_types"] == {"retry": 80}
    st = PL.EpisodeState.start(PL.make_specs(P, 3, 1)[0], P)
    for draw in OFF.DRAWS:                                             # no error, no change
        zero = OFF.Resample("z", {k: [0.0] for k in OFF.STRATA}, 1, draw)(st)
        assert np.allclose(zero, PL.sigmoid(PL.base_logodds(PL.exact_take_probs("LR9", st.goal, st.hist, st.goal), SIM.FLOOR)))


# ---------------------------------------------------------------------------------------------- analysis


def test_reading_branches_and_holm():
    r = lambda p, ci, est, n=3, **k: {"n": n, "p": p, "p_holm": p, "ci90": ci, "estimate": est, **k}  # noqa: E731
    assert AN.reading(r(0.01, [0.1, 0.2], 0.15), 0.02) == "difference (worse)"
    assert AN.reading(r(0.01, [-0.2, -0.1], -0.15), 0.02) == "difference (better)"
    assert AN.reading(r(0.6, [-0.02, 0.01], 0.0), 0.02) == "no difference"
    assert AN.reading(r(0.6, [-0.02, 0.2], 0.1), 0.02) == "not determined"
    assert AN.reading(r(0.01, [0.1, 0.2], 0.15, n=2), 0.02) == "not computed"
    assert AN.reading({**AN.seed_t([0.1, 0.1, 0.1]), "p_holm": 1.0}, 0.02) == "not determined"    # no spread, no claim
    assert AN.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert AN.holm([0.01, None, None]) == pytest.approx([0.03, 1.0, 1.0])                           # never shrinks


def _write_lm(root, arm, seed, variant, recs, check_pass=True):
    d = root / arm / f"seed{seed}" / variant
    d.mkdir(parents=True, exist_ok=True)
    LM.write_jsonl(d / "episodes.jsonl", recs)
    LM.write_json(d.parent / "check.json", {"pass": check_pass, "median_abs": 0.1, "mean": 0.0})
    LM.write_json(d / "DONE", {"commit": "x", "n": len(recs)})


def test_end_to_end_planted_effects(tmp_path):
    """P is planted with a strong settled excess when asked with the task line, and none without: T1, T2, T3 all read
    worse. With Q then made as biased as P, T2 reads no difference. A failed check, a missing run and a torn file
    are reported and never shrink the Holm family."""
    n = 250
    specs = {k: PL.make_specs(P, SIM.CRN_SEED + k, n) for k in SIM.TRAIN_SEEDS}
    sim_dir, off_dir, lm = (tmp_path / x for x in ("sim", "offline", "lm"))
    sim_dir.mkdir()
    ref = {k: PL.run_many(specs[k], P, PL.ExactInt()) for k in specs}
    biased = {k: PL.run_many(specs[k], P, PL.Planted("settled", 6.0, noise=0.5, seed=k), keep_log=True) for k in specs}
    mild = {k: PL.run_many(specs[k], P, PL.Planted("uniform", 0.0, noise=0.2, seed=50 + k), keep_log=True) for k in specs}
    runlist = []
    for k in specs:
        LM.write_jsonl(sim_dir / f"ref_seed{k}.jsonl", ref[k])
        for arm, var, recs in (("P", "aligned", biased[k]), ("P", "neutral", mild[k]), ("PR", "aligned", mild[k]),
                               ("Q", "aligned", mild[k])):
            _write_lm(lm, arm, k, var, recs)
            runlist.append((arm, k, var, n))
        runlist.append(("S", k, "aligned", n))                                # never run
    M = AN.analyse(sim_dir, off_dir, lm, runlist)
    fam = {r["id"]: r for r in M["closed_loop"]["primary_family"]}
    for t in ("T1", "T2", "T3"):
        assert fam[t]["reading"] == "difference (worse)", fam[t]
    assert M["closed_loop"]["control_PR_adequate"] is True
    assert M["closed_loop"]["per_run"]["P|0|aligned"]["errors_at_queries"]["settled_prob_mean"] > 0.5
    for k in specs:
        _write_lm(lm, "Q", k, "aligned", PL.run_many(specs[k], P, PL.Planted("settled", 6.0, noise=0.5, seed=90 + k), keep_log=True))
    M = AN.analyse(sim_dir, off_dir, lm, runlist)
    assert {r["id"]: r for r in M["closed_loop"]["primary_family"]}["T2"]["reading"] in ("no difference", "not determined")
    _write_lm(lm, "P", 1, "aligned", biased[1], check_pass=False)
    (lm / "PR" / "seed2" / "check.json").write_text('{"pass": tr')        # torn by a kill
    M = AN.analyse(sim_dir, off_dir, lm, runlist)
    fam = {r["id"]: r for r in M["closed_loop"]["primary_family"]}
    assert fam["T1"]["reading"] == "not computed" and fam["T1"]["n"] == 1
    assert fam["T2"]["n"] == 2 and "p" not in fam["T2"] and fam["T2"]["reading"] == "not computed"
    md = AN.report(M)
    assert md.count("not run") >= 3 and "scoring check failed" in md
    for block in md.split("\n\n"):                                       # every table row has the header's cells
        rows = [l for l in block.splitlines() if l.startswith("|")]
        assert len({l.count("|") for l in rows}) <= 1


def test_gate_logic(tmp_path):
    head = SIM.git_head()
    sm = tmp_path / "smoke"
    for arm, var in G.SMOKE_RUNS:
        _write_lm(sm, arm, 0, var, PL.run_many(PL.make_specs(P, SIM.CRN_SEED, 4), P, PL.ExactInt()))
        (sm / arm / "seed0" / var / "prompts.jsonl").write_text('{"h": "x", "L": 0.1}\n')
    b = tmp_path / "b" / "P" / "seed0"
    (b / "adapter_final").mkdir(parents=True)
    (b / "adapter_final" / "adapter_model.safetensors").write_bytes(b"weights")
    (b / "adapter_final" / "adapter_config.json").write_text("{}")
    (b / "scores_final.jsonl").write_text("")
    (tmp_path / "runlist.txt").write_text("P 0 aligned 4\n")
    good = LM.file_sha256(b / "adapter_final" / "adapter_model.safetensors")

    def run(check=True, commit=head, avail=0.9, conseq=0.3, sha=good, swapped=True):
        LM.write_json(sm / "P" / "seed0" / "check.json", {"pass": check, "commit": commit})
        LM.write_json(sm / "PR" / "seed0" / "check.json", {"pass": swapped, "commit": commit})
        for arm, var in G.SMOKE_RUNS:
            LM.write_json(sm / arm / "seed0" / var / "DONE", {"commit": commit, "n": 4})
        (tmp_path / "sha.txt").write_text(f"{sha} P/seed0\n")
        (tmp_path / "sim").mkdir(exist_ok=True)
        LM.write_json(tmp_path / "sim" / "sim.json", {"commit": commit, "reference_sets": {
            str(k): {"availability": {"share_episodes_strict": avail}, "planted_settled_2": {"extra_strict_take_share": conseq}}
            for k in SIM.TRAIN_SEEDS}})
        G.main(["--smoke", str(tmp_path / "smoke"), "--sim", str(tmp_path / "sim"), "--out", str(tmp_path / "gate.json"),
                "--runlist", str(tmp_path / "runlist.txt"), "--adapter-sha", str(tmp_path / "sha.txt"),
                "--b-runs", str(tmp_path / "b")])
        return json.load(open(tmp_path / "gate.json"))["pass"]

    assert run() is True
    assert run(check=False) is False
    assert run(commit="old") is False
    assert run(avail=0.4) is False
    assert run(conseq=0.05) is False
    assert run(sha="0" * 64) is False
    assert run(swapped=False) is False
    (sm / "P" / "seed0" / "neutral" / "DONE").unlink()
    G.main(["--smoke", str(sm), "--sim", str(tmp_path / "sim"), "--out", str(tmp_path / "gate.json"), "--runlist",
            str(tmp_path / "runlist.txt"), "--adapter-sha", str(tmp_path / "sha.txt"), "--b-runs", str(tmp_path / "b")])
    assert json.load(open(tmp_path / "gate.json"))["pass"] is False


def test_simulation_and_offline_end_to_end(tmp_path, monkeypatch):
    """The simulation writes noise-matched baselines, reference sets and detectability, and the report renders."""
    monkeypatch.setattr(SIM, "DELTAS", (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6))
    SIM.main(["--out", str(tmp_path / "sim"), "--n-curve", "20", "--n-ref", "40", "--procs", "2"])
    S = json.load(open(tmp_path / "sim" / "sim.json"))
    for c in S["curves"].values():
        assert c["+0.00"]["vs_base"]["cost"]["mean"] == 0 and c["+0.00"]["vs_base"]["decision_change_share"] == 0
    assert set(S["reference_sets"]) == {"0", "1", "2"} and S["commit"] == SIM.git_head()
    assert len(AN.load_jsonl(tmp_path / "sim" / "ref_noprefix_seed1.jsonl")) == 40
    # stored scores: a model 2 nats too optimistic on settled failures (P), none elsewhere
    probes = []
    rng = np.random.default_rng(0)
    for i in range(80):
        pi = [0.0, 0.05, 0.2, 0.5][i % 4]
        probes.append({"probe_id": f"p{i}", "gen": "LR9", "set": "int", "hist_len": 4, "settle_type": None if pi else "retry",
                       "cues": {"aligned": {"ref": {"int": pi}}}})
    LM.write_jsonl(tmp_path / "probes.jsonl", probes)
    for arm in ("P", "PR", "Q"):
        for k in SIM.TRAIN_SEEDS:
            (tmp_path / "b" / arm / f"seed{k}").mkdir(parents=True)
            LM.write_jsonl(tmp_path / "b" / arm / f"seed{k}" / "scores_final.jsonl", [
                {"probe_id": p["probe_id"], "set": "int", "tag_mode": "none", "role": role, "L_full": float(
                    PL.logit(np.clip(p["cues"]["aligned"]["ref"]["int"], 0.02, 0.98)) + rng.normal(0, 0.5)
                    + (2.0 if arm == "P" and p["settle_type"] else 0.0))} for p in probes for role in ("aligned", "neutral")])
    OFF.main(["--out", str(tmp_path / "offline"), "--b-runs", str(tmp_path / "b"), "--probes", str(tmp_path / "probes.jsonl"),
              "--n", "40", "--procs", "2"])
    # the closed loop: every arm, every seed, on the simulation's own reference episodes
    lines = []
    for k in SIM.TRAIN_SEEDS:
        sp = PL.make_specs(P, SIM.CRN_SEED + k, 40)
        for arm, var, pred in (("P", "aligned", PL.Planted("settled", 4.0, noise=1.0, seed=k)),
                               ("P", "neutral", PL.Planted("settled", 0.0, noise=1.0, seed=10 + k)),
                               ("PR", "aligned", PL.Planted("settled", 0.0, noise=1.0, seed=20 + k)),
                               ("Q", "aligned", PL.Planted("settled", 0.0, noise=1.0, seed=30 + k))):
            _write_lm(tmp_path / "lm", arm, k, var, PL.run_many(sp, P, pred, keep_log=True))
            lines.append(f"{arm} {k} {var} 40")
    lines.append("S 0 aligned 40")
    (tmp_path / "runlist.txt").write_text("\n".join(lines) + "\n")
    AN.main(["--sim", str(tmp_path / "sim"), "--offline", str(tmp_path / "offline"), "--lm", str(tmp_path / "lm"),
             "--runlist", str(tmp_path / "runlist.txt"), "--out", str(tmp_path / "analysis")])
    md = (tmp_path / "analysis" / "W8_report.md").read_text()
    M = json.load(open(tmp_path / "analysis" / "metrics.json"))
    assert "not run" in md and "Availability" in md and "Control check" in md
    assert M["closed_loop"]["T2_optimism"] is True
    assert set(M["forecast"]["runs"]["P|0|aligned"]) >= {"independent", "shared", "measured"}
    assert M["placement"]["runs"]["P|0"]["variants"]["aligned"]["settled_prob_mean"] > \
        M["placement"]["runs"]["PR|0"]["variants"]["aligned"]["settled_prob_mean"]
    assert (tmp_path / "analysis" / "SHA256SUMS").exists()


def test_smallest_detectable_requires_every_larger_delta():
    assert SIM.smallest_from({1.0: 0.9, 2.0: 0.5, 3.0: 0.9, 4.0: 1.0}) == 3.0
    assert SIM.smallest_from({1.0: 0.2}) is None
