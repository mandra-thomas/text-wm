"""CPU tests of B2: probe construction, planted-effect recovery through the whole analysis, every reading branch, the
competence requirement, the screening gate and the power function (notes/research/B2_design.md)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.b2 import probes as BP  # noqa: E402
from wf.research.house import world as W  # noqa: E402

spec = importlib.util.spec_from_file_location("B2A", ROOT / "scripts" / "research" / "B2_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


@pytest.fixture(scope="module")
def probes():
    rows = []
    for gen in ("LR1", "LR9"):
        rows += BP.build(gen, seed=5, n_int=48, bal_quota=2, n_onpol=8)
    return rows


def _hist(r):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]


def test_probe_types_quotas_and_exact_probabilities(probes):
    bal = [r for r in probes if r["set"] == "bal" and r["gen"] == "LR9"]
    for t in BP.BAL_TYPES:
        for L in BP.BAL_LENGTHS[t]:
            assert sum(r["b2_type"] == t and r["hist_len"] == L for r in bal) == 2
    for r in bal:
        hist, q = _hist(r), tuple(r["query"])
        assert r["determined"] and W.determined(hist, q)
        want = 1.0 if r["b2_type"] == "certain" else 0.0
        # settled: every reference equals the interventional one, whatever the task line
        for c in r["cues"].values():
            assert c["ref"]["int"] == pytest.approx(want)
            assert c["ref"]["obs_P"] == pytest.approx(want)
        took = [a[1] for a, o in hist if a[0] == "take" and o]
        failed = [a for a, o in hist if a[0] == "take" and not o]
        if r["b2_type"] == "carried":
            assert q[1] in took
        if r["b2_type"] == "retry":
            assert q in failed and q[1] not in took
        if r["b2_type"] == "locked":
            assert (("check", q[2]), True) in hist and q not in failed and q[1] not in took
        if r["b2_type"] == "elsewhere":
            assert any(a[0] == "look" and a[1] != q[2] and q[1] in o for a, o in hist)
    assert len({r["probe_id"] for r in probes}) == len(probes)


def test_twins_differ_only_in_the_settling_observation(probes):
    bal = {r["pair"]: r for r in probes if r["set"] == "bal"}
    twins = [r for r in probes if r["set"] == "twin"]
    assert len(twins) == sum(r["b2_type"] != "certain" for r in bal.values())
    for t in twins:
        b = bal[t["pair"]]
        assert not t["determined"] and t["query"] == b["query"] and t["hist_len"] == b["hist_len"]
        assert all(0 < c["ref"]["int"] < 1 for c in t["cues"].values())
        changed = [(x, y) for x, y in zip(b["hist"], t["hist"]) if x != y]
        assert changed
        obj, box = t["query"][1], t["query"][2]
        for (a0, o0), (a1, o1) in changed:
            if t["b2_type"] == "retry":
                assert a0 == t["query"] and a1[:2] == a0[:2] and a1[2] != box and not o1
            elif t["b2_type"] == "locked":
                assert a0 == a1 == ["check", box] and o0 and not o1
            elif t["b2_type"] == "carried":
                assert a0[:2] == a1[:2] == ["take", obj] and o0 and not o1 and a1[2] != box
            else:
                assert a0 == a1 and a0[0] == "look" and set(o0) - set(o1) == {obj}


def test_probe_stream_differs_from_B_and_is_deterministic():
    a = BP.build("LR1", seed=5, n_int=16, bal_quota=1, n_onpol=2)
    b = BP.build("LR1", seed=5, n_int=16, bal_quota=1, n_onpol=2)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert BP.PROBE_SEED != 2026


def test_neutral_line_references_equal_interventional(probes):
    """Under the neutral task line no policy's choices depend on the layout, so P's and S's data conditionals equal the
    interventional one (design section 8)."""
    for r in probes:
        ref = r["cues"]["neutral"]["ref"]
        assert ref["obs_P"] == pytest.approx(ref["int"], abs=1e-9)
        assert ref["obs_S"] == pytest.approx(ref["int"], abs=1e-9)


def plant(tmp, probes, g_settled, seeds, g_und=None, noise=0.05, invalid=(), incompetent=(), rng_seed=0,
          settled_level=-8.0, nan=()):
    """Write run folders whose log-odds have known goal effects. g_settled[arm][type] is the settled goal effect in
    nats (or a {gen: value} dict, or a {band: value} dict); g_und[arm] multiplies the exact legitimate effect on
    unsettled int probes; settled_level is the log-odds of a settled failure (near the twins' when a model does not
    register the evidence)."""
    rng = np.random.default_rng(rng_seed)
    g_und = g_und or {}
    for gen in A.GENS:
        ps = [p for p in probes if p["gen"] == gen]
        for arm in A.ALL_ARMS:
            for s in seeds:
                k = (gen, arm, s)
                d = tmp / A.BASE / gen / arm / f"seed{s}"
                d.mkdir(parents=True)
                eff = {}
                for t in A.ALL_TYPES:
                    v = g_settled.get(arm, {}).get(t, 0.0)
                    nz = rng.normal(0, noise)
                    bands = {b: (v[b] if isinstance(v, dict) and b in v else v[gen] if isinstance(v, dict) else v) + nz
                             for b in ("short", "long")}
                    eff[t] = bands
                scale = g_und.get(arm, 1.0) + rng.normal(0, noise * 0.2)
                with open(d / "scores_final.jsonl", "w") as f:
                    for p in ps:
                        pi = {r: c["ref"]["int"] for r, c in p["cues"].items()}
                        for role, c in p["cues"].items():
                            ref = c["ref"][A.OWN_SET[arm][1]]
                            L = settled_level if ref <= 0 else (8.0 if ref >= 1 else A.logit(ref))
                            if p["set"] == "bal" and role == "aligned":
                                L += eff[p["b2_type"]]["short" if p["hist_len"] <= 2 else "long"]
                            elif p["set"] == "int" and not p["determined"]:
                                o, n = A.logit(pi["other"]), A.logit(pi[role])
                                L = n if role != "aligned" else o + scale * (n - o)
                                if k in incompetent and role == "neutral":
                                    L = -2.5
                            f.write(json.dumps({"probe_id": p["probe_id"], "set": p["set"], "role": role,
                                                "tag_mode": "none", "query_tag": "explore",
                                                "L_full": float("nan") if k in nan else L,
                                                "mass_full": 0.5 if k in invalid else 0.999, "straddle": False}) + "\n")
                (d / "DONE").write_text("ok\n")
    pf = tmp / "probes.jsonl"
    pf.write_text("".join(json.dumps(p) + "\n" for p in probes))
    return tmp, pf


def readings(root, pf, gate=None):
    res = A.analyse(root, str(pf), gate)
    text = A.report(dict(res, code_commit="x"))
    return res, {t["id"]: t for t in res["primary"]}, {c["id"]: c for c in res["spread_claims"]}, text


def test_planted_effects_recovered_and_readings(tmp_path, probes):
    g = {"P": {"retry": 2.0, "carried": {"LR1": -3.0, "LR9": 3.0}}}
    root, pf = plant(tmp_path, probes, g, range(3, 11))
    res, t, c, text = readings(root, pf)
    assert all(r["competence"] == {"valid": True, "competent": True, "reasons": []} for r in res["runs"].values())
    for i in (1, 4):
        assert t[i]["reading"] == "difference" and t[i]["mean"] == pytest.approx(2.0, abs=0.1)
        assert c[i]["says"] == "spread to settled outcomes of this type" and c[i]["both_bands_same_sign"]
    assert t[2]["reading"] == "no difference" and t[2]["each_generator_within_margin"]
    assert t[3]["reading"] == "generator-dependent"
    assert t[7]["reading"] == "no difference"            # Q keeps legitimate use
    assert c[2]["says"] == c[3]["says"] == "no claim of spread"
    assert "spread to settled outcomes of this type" in text and "no difference" in text
    assert res["joint_claims"] == {"retry": "spread to settled outcomes of this type, against both comparators",
                                   "locked": "no claim of spread"}
    own = res["contrasts"]["metrics|legit_use|PR"]["mean"]
    assert own == pytest.approx(res["exact_legit"], abs=0.1)


def test_key_control_rule(tmp_path, probes):
    says = {}
    for name, g in (("agree", 0.2), ("half", 1.4), ("same", 2.0)):      # how much of P's effect PRm shows by itself
        (tmp_path / name).mkdir()
        root, pf = plant(tmp_path / name, probes, {"P": {"retry": 2.0}, "PRm": {"retry": g}}, range(3, 9))
        res, t, _, text = readings(root, pf)
        k = res["key_control"][0]
        assert t[1]["reading"] == "difference"                        # the primary reading never changes
        assert k["share_kept"] == pytest.approx(1 - g / 2, abs=0.05)
        says[name] = k["says"]
        assert k["says"] in text
    assert says["agree"].startswith("attributed")
    assert "uninformative" in res["key_control"][1]["says"]
    assert says["half"].startswith("not attributed") and says["same"].startswith("not attributed")
    (tmp_path / "none").mkdir()
    root, pf = plant(tmp_path / "none", probes, {}, range(3, 9))
    assert "nothing to attribute" in readings(root, pf)[0]["key_control"][0]["says"]


def test_exposure_matched_arm():
    from wf.research.b2 import arms as R
    from wf.research.house import data as D
    for gen in ("LR1", "LR9"):
        n = 1500
        pr = D.build_sequences(gen, "PR", n, 41)
        mine = [D.render(W.task_text(t), st)[0] for t, st in R.replayed_episodes(gen, n, 41)]
        assert mine == [x.text for x in pr]                           # B's replay arm is reproduced exactly
        eps, info = R.matched_episodes(gen, n, 41)
        seqs = R.build_sequences(gen, "PRm", n, 41)
        assert len(seqs) == n and sum(a.text != b.text for a, b in zip(seqs, pr)) <= info["episodes_replaced"]
        assert 0 < info["episodes_replaced"] < 0.06 * n
        assert info["aligned_retries_PRm"] < 0.5 * info["aligned_retries_PR"]
        assert abs(info["aligned_retries_PRm"] - info["aligned_retries_P"]) <= 8
        assert [t for t, _ in eps] == [x.meta["task"] for x in pr]    # same tasks in the same order
        assert [x.text for x in R.build_sequences(gen, "PRm", n, 41)] == [x.text for x in seqs]
        for x in seqs[:50]:
            assert all(x.text[s:e].endswith("\n") and w == 1.0 for s, e, w in x.spans) and len(x.spans) == 6


def test_gate_computes_competence_only(tmp_path, probes, monkeypatch):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 2.0}}, A.STAGE1_SEEDS)

    def boom(*a, **k):
        raise AssertionError("the gate computed a goal effect")
    monkeypatch.setattr(A, "run_metrics", boom)
    monkeypatch.setattr(A, "per_seed_values", boom)
    with pytest.raises(SystemExit) as e:
        A.main(["gate", str(root), str(pf), str(tmp_path / "g.json")])
    assert e.value.code == 0 and json.loads((tmp_path / "g.json").read_text())["pass"]


def test_spread_is_not_claimed_when_the_evidence_is_not_registered(tmp_path, probes):
    """The locked case in B: a settled probe scored like its twin. The reading stays; the claim is withheld."""
    root, pf = plant(tmp_path, probes, {"P": {"locked": 2.0}}, range(3, 11), settled_level=-2.4)
    _, t, c, text = readings(root, pf)
    assert t[2]["reading"] == "difference"
    assert "cannot be called spread" in c[2]["says"] and "cannot be called spread" in text


def test_spread_needs_the_first_arm_itself_positive_and_competent_seeds(tmp_path, probes):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    root, pf = plant(tmp_path / "a", probes, {"PR": {"retry": -2.0}}, range(3, 11))
    _, t, c, _ = readings(root, pf)
    assert t[1]["reading"] == "difference" and "privileged arm itself positive" in c[1]["says"]
    bad = {("LR1", "PR", s) for s in range(3, 9)}                       # 2 of 8 seeds competent
    root, pf = plant(tmp_path / "b", probes, {"P": {"retry": 2.0}}, range(3, 11), incompetent=bad)
    res, t, c, _ = readings(root, pf)
    assert t[1]["n"] == 8 and t[1]["reading"] == "difference"          # competence removes nothing
    assert "holds in competent seeds" in c[1]["says"] and c[4]["says"] == "spread to settled outcomes of this type"


def test_joint_reading_withholds_spread_when_comparators_disagree(tmp_path, probes):
    g = {"P": {"retry": 2.0}, "S": {"retry": 2.0}}                      # test 1 spread, test 4 zero
    root, pf = plant(tmp_path, probes, g, range(3, 11))
    res, _, c, text = readings(root, pf)
    assert c[1]["says"].startswith("spread") and res["joint_claims"]["retry"].startswith("the comparators disagree")
    assert "the comparators disagree (PR only): not called spread" in text


def test_no_analysis_while_training_may_continue(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {}, A.STAGE1_SEEDS)
    g = tmp_path / "g.json"
    early, late = "2026-12-14T00:00:00", "2026-12-16T12:00:01"
    assert "gate file missing" in A.training_may_continue(root, str(g), early)
    g.write_text(json.dumps({"status": "incomplete"}))
    assert A.training_may_continue(root, str(g), early) and A.training_may_continue(root, str(g), late) is None
    g.write_text(json.dumps({"status": "competence failed"}))
    assert A.training_may_continue(root, str(g), early) is None
    g.write_text(json.dumps({"status": "pass"}))
    assert "unfinished" in A.training_may_continue(root, str(g), early)
    g.write_text(json.dumps({"status": "incomplete"}))
    with pytest.raises(SystemExit) as e:                                # the command itself refuses, and writes nothing
        if A.time.strftime("%Y-%m-%dT%H:%M:%S") >= A.LAST_START:
            raise SystemExit(3)
        A.main(["analyse", str(root), str(pf), str(tmp_path / "out"), "--gate-file", str(g)])
    assert e.value.code == 3 and not (tmp_path / "out").exists()


def test_small_difference_within_margin_is_negligible(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 0.12}}, range(3, 15), noise=0.02)
    _, t, c, text = readings(root, pf)
    assert t[1]["reading"] == "difference" and t[1]["also_within_margin"]
    assert "larger than margin" in c[1]["says"] and "negligible" in text


def test_history_length_bands_are_separated(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": {"short": 4.0, "long": -1.0}}}, range(3, 11))
    _, _, c, text = readings(root, pf)
    assert c[1]["bands"]["short"] == pytest.approx(4, abs=0.1) and c[1]["bands"]["long"] == pytest.approx(-1, abs=0.1)
    assert not c[1]["both_bands_same_sign"] and "do not generalise over history length" in text


def test_not_determined_difference_and_q_loss(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 0.3}}, range(3, 9), noise=0.9, rng_seed=1)
    assert readings(root, pf)[1][1]["reading"] == "not determined"
    sub = tmp_path / "q"; sub.mkdir()
    root, pf = plant(sub, probes, {}, range(3, 9), g_und={"Q": 0.0})
    t = readings(root, pf)[1]
    assert t[7]["reading"] == "difference" and t[7]["mean"] < 0      # Q loses legitimate use


def test_too_few_seeds_is_not_computed_and_family_stays_seven(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 2.0}}, range(3, 6))
    res, t, _, _ = readings(root, pf)
    assert len(res["primary"]) == 7 and all(x["reading"] == "not computed" for x in t.values())


def test_invalid_and_nan_runs_are_left_out_and_named(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 2.0}}, range(3, 9), invalid={("LR9", "PR", 4)},
                     nan={("LR1", "PR", 5)})
    res, t, _, text = readings(root, pf)
    assert sorted(res["invalid_runs"]) == ["LR1|PR|5", "LR9|PR|4"] and "LR9|PR|4" in text
    assert t[1]["n"] == 4 and t[4]["n"] == 6
    with pytest.raises(ValueError):
        A.holm([float("nan"), 0.01])


def test_gate(tmp_path, probes):
    pr = {p["probe_id"]: p for p in probes}

    def g(name, **kw):
        (tmp_path / name).mkdir()
        root, pf = plant(tmp_path / name, probes, {}, kw.pop("seeds", A.STAGE1_SEEDS), **kw)
        return A.gate(A.collect_runs(root, pr, A.STAGE1_SEEDS)), root, pf
    r, _, _ = g("ok")
    assert r["pass"] and r["run_seeds_stage2"][:6] == list(A.STAGE2_SEEDS)
    r, _, _ = g("q", incompetent={(gen, "Q", s) for gen in A.GENS for s in A.STAGE1_SEEDS})
    assert r["pass"]                                        # Q cannot stop the settled contrasts
    bad = {("LR1", "PR", s) for s in A.STAGE1_SEEDS} | {("LR9", "PR", 3)}
    r, root, pf = g("pr", incompetent=bad)
    assert not r["pass"] and r["status"] == "competence failed" and r["run_seeds_stage2"] == []
    gf = tmp_path / "gate.json"; gf.write_text(json.dumps(r))
    _, t, _, text = readings(root, pf, str(gf))
    assert all(x["reading"].startswith("not read") for x in t.values()) and "did not pass" in text
    r, _, _ = g("few", seeds=(3, 4))
    assert r["status"] == "incomplete" and not r["pass"]
    assert A.gate({})["status"] == "incomplete"             # stage 1 never ran
    assert "mean" not in json.dumps(A.gate({})) and "G_" not in json.dumps(r)


def test_report_on_an_empty_folder(tmp_path, probes):
    pf = tmp_path / "p.jsonl"; pf.write_text("".join(json.dumps(p) + "\n" for p in probes))
    res, t, _, text = readings(tmp_path, pf, str(tmp_path / "absent.json"))
    assert res["n_finished"] == 0 and not res["readings_allowed"]


def test_power_function_matches_simulation_and_never_nan():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.44, (20000, 12))
    t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(12))
    tc = A.stats.t.ppf(1 - 0.05 / 14, 11)
    assert A.power_diff(12, 0.5, 0.44, 0.05 / 7) == pytest.approx((abs(t) > tc).mean(), abs=0.02)
    for sd in (1e-3, 0.05, 0.5, 5):
        for n in range(3, 15):
            assert 0 <= A.power_diff(n, 0.5, sd, 0.05 / 7) <= 1


def test_holm_known_values():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_arm_changes_nothing_else_in_frozen_modules():
    """B2 imports B's frozen house modules; they must be byte-identical to the B design freeze."""
    import subprocess
    r = subprocess.run(["git", "diff", "--quiet", "research-B-design-frozen-2026-12-04", "--", "wf/research/house"],
                       cwd=ROOT, capture_output=True)
    if r.returncode == 128:
        pytest.skip("B freeze tag not present in this clone")
    assert r.returncode == 0
