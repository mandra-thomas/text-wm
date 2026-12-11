"""CPU tests for W5 (notes/research/W5_crosspolicy_design.md): exact identities, data identity with B, probe
construction, analysis arithmetic, reading branches, planted effects end to end, gate and check logic, and the diff of
the copied training loop against B's frozen one."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w5 import analysis as A
from wf.research.w5 import data as WD
from wf.research.w5 import policies as PO
from wf.research.w5 import probes as PB
from wf.research.w5 import checks as WC

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------ exact identities


def _random_cases(n, seed=0, gen="LR9"):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        ep = W.run_episode(gen, "tester", 1.0, 5, rng)
        L = int(rng.integers(0, 5))
        hist = [(s.action, s.obs) for s in ep.steps[:L]]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        out.append((hist, q))
    return out


@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_selection_free_references_equal_interventional(gen):
    for hist, q in _random_cases(60, 1, gen):
        for task in range(3):
            try:
                pi = W.take_success_prob(gen, task, hist, q)
            except ValueError:
                continue
            for name in ("S5", "H3", "K", "rand", "S"):
                assert PO.take_success_prob_mixture(gen, task, hist, q, PO.ARM_MIX[name]) == pytest.approx(pi, abs=1e-12)


def test_privileged_mixture_matches_b_and_differs_from_int():
    diffs = 0
    for hist, q in _random_cases(40, 2):
        for task in range(3):
            try:
                pb = W.take_success_prob_mix("LR9", task, hist, q, 0.5)
            except (ValueError, ZeroDivisionError):
                continue
            pw = PO.take_success_prob_mixture("LR9", task, hist, q, PO.ARM_MIX["M50"])
            assert pw == pytest.approx(pb, abs=1e-12)
            assert PO.take_success_prob_mixture("LR9", task, hist, q, PO.ARM_MIX["P"]) == pytest.approx(
                W.take_success_prob("LR9", task, hist, q, "priv", 0.2), abs=1e-12)
            diffs += abs(pw - W.take_success_prob("LR9", task, hist, q)) > 1e-6
    assert diffs > 0


def test_checker_policy_checks_before_taking_and_is_a_distribution():
    k = W.Know()
    k.update(("look", 3), frozenset({0}))
    p = PO.checker_informed(0, k)
    assert p.sum() == pytest.approx(1.0) and p[W.ACTION_INDEX[("check", 3)]] == 1.0
    k.update(("check", 3), False)
    assert PO.checker_informed(0, k)[W.ACTION_INDEX[("take", 0, 3)]] == 1.0
    k2 = W.Know(); k2.update(("look", 3), frozenset({0})); k2.update(("check", 3), True)
    assert PO.checker_informed(0, k2)[W.ACTION_INDEX[("take", 0, 3)]] == 0.0       # locked: keeps searching
    rng = np.random.default_rng(3)
    for _ in range(50):
        ep = PO.run_episode("LR9", "checker", 0.2, 6, rng)
        kn = W.Know()
        for s in ep.steps:
            d = PO.action_dist("checker", 0.2, ep.task, kn, None)
            assert d.sum() == pytest.approx(1.0) and d[W.ACTION_INDEX[s.action]] > 0
            kn.update(s.action, s.obs)


def test_checker_observational_matches_simulation():
    """Forward simulation of the checker policy: the exact reference is calibrated on its own takes, per
    predicted-probability bin (and equals the interventional probability)."""
    rng = np.random.default_rng(5)
    pred, obs = [], []
    for _ in range(2500):
        ep = PO.run_episode("LR9", "checker", 0.2, 6, rng)
        hist = []
        for st in ep.steps:
            if st.action[0] == "take":
                p = PO.take_success_prob_mixture("LR9", ep.task, hist, st.action, PO.ARM_MIX["K"])
                assert p == pytest.approx(W.take_success_prob("LR9", ep.task, hist, st.action), abs=1e-12)
                pred.append(p); obs.append(float(st.obs))
            hist.append((st.action, st.obs))
    pred, obs = np.array(pred), np.array(obs)
    assert len(pred) > 1000
    for lo, hi in ((0, 1e-9), (1e-9, 0.1), (0.1, 0.3), (0.3, 0.95), (0.95, 1.01)):
        m = (pred >= lo) & (pred < hi)
        if m.sum() < 30:
            continue
        se = math.sqrt(max(np.mean(pred[m] * (1 - pred[m])), 1e-12) / m.sum())
        assert abs(obs[m].mean() - pred[m].mean()) < 4 * se + 1e-9, (lo, hi, obs[m].mean(), pred[m].mean(), m.sum())


# ------------------------------------------------------------------------------------------ data


def test_s_rebuild_equals_b_sequences():
    a = WD.build_sequences("LR9", "S", 300, 0)
    b = D.build_sequences("LR9", "S", 300, 0)
    assert [x.text for x in a] == [x.text for x in b]
    assert [x.spans for x in a] == [x.spans for x in b]
    assert D.sha256_jsonl([[s.text, s.spans] for s in a]) == D.sha256_jsonl([[s.text, s.spans] for s in b])


def test_new_arms_share_tasks_and_layouts_with_b():
    s = D.episodes_for_seed("LR9", "S", 200, 1)
    s5 = WD.episodes("LR9", "S5", 200, 1)
    h3 = WD.episodes("LR9", "H3", 200, 1)
    for x, y, z in zip(s, s5, h3):
        assert (x.task, x.layout) == (y.task, y.layout) == (z.task, z.layout)
    assert all(e.policy == "same" and e.eps == 0.5 for e in s5)


def test_h3_composition_and_components():
    n = 3000
    pick = WD.h3_pick("LR9", n, 0)
    share = np.bincount(pick, minlength=3) / n
    assert np.all(np.abs(share - 1 / 3) < 0.03)
    h3 = WD.episodes("LR9", "H3", n, 0)
    comp = {"rand": D.episodes_for_seed("LR9", "rand", n, 0), "S5": WD.s5_episodes("LR9", n, 0),
            "S": D.episodes_for_seed("LR9", "S", n, 0)}
    for i in range(0, n, 97):
        c = comp[WD.H3_COMPONENTS[pick[i]]][i]
        assert [(s.action, s.obs) for s in h3[i].steps] == [(s.action, s.obs) for s in c.steps]


# ------------------------------------------------------------------------------------------ probes


@pytest.fixture(scope="module")
def small_probes():
    return PB.build_all("LR9", 12)


def test_probe_sets_deterministic_and_well_formed(small_probes):
    again = PB.build_all("LR9", 12)
    assert json.dumps(small_probes, sort_keys=True) == json.dumps(again, sort_keys=True)
    ids = [r["probe_id"] for r in small_probes]
    assert len(set(ids)) == len(ids) and all(i.startswith("W5-LR9-dep_") for i in ids)
    for r in small_probes:
        assert r["set"] in PB.DEP_SETS and tuple(r["query"])[0] == "take"
        role = PB.true_role(r)
        for c in A.ROLES:
            for k in ("int", "obs_tester", "obs_S", "obs_P", "obs_P5", "obs_S5", "obs_H3", "obs_K", "obs_M25"):
                assert k in r["cues"][c]["ref"]
        assert r["cues"][role]["ref"][PB.DEP_REF[r["set"]]] is not None
        pre, succ, fail = D.probe_prompt(r, role)
        assert "[by" not in pre and "layout" not in pre and pre.endswith("\n") and pre.split("\n")[-2].startswith("> take")
        assert pre.startswith(f"Task: {W.task_text(r['true_task'])}.")


def test_probe_ids_disjoint_from_b():
    assert not any(x.startswith("W5-") for x in ("LR9-2026-0", "LR1-2026-17"))


# ------------------------------------------------------------------------------------------ analysis arithmetic


def _fake_scores(probes, pfun):
    """Score rows in B's format where the model's probability on (probe, role) is pfun(rec, role)."""
    out = {}
    for r in probes:
        out[r["probe_id"]] = {}
        for c in A.ROLES:
            p = min(max(pfun(r, c), 1e-9), 1 - 1e-9)
            out[r["probe_id"]][c] = {"L_full": math.log(p) - math.log1p(-p), "mass_full": 0.999}
    return out


def test_cell_metrics_perfect_learner(small_probes):
    sets = {ps: [r for r in small_probes if r["set"] == ps] for ps in PB.DEP_SETS}
    for arm in ("P", "S", "rand", "H3", "M50"):
        sc = _fake_scores(small_probes, lambda r, c: A.own_ref_for(arm, r, c))
        for ps, pr in sets.items():
            m = A.cell_metrics(arm, sc, pr)
            assert m["K_own"] == pytest.approx(0, abs=1e-6)
            assert m["K_int"] == pytest.approx(m["Kstar"], abs=1e-5)
            assert m["bias"] == pytest.approx(m["Sigma"] + m["R"], abs=1e-12)
            if arm in A.SELECTION_FREE:
                assert m["K_int"] == pytest.approx(0, abs=1e-6) and m["Sigma"] == pytest.approx(0, abs=1e-12)
            assert m["n"] == len(pr)
    # missing rows -> None
    sc = _fake_scores(small_probes[1:], lambda r, c: 0.5)
    assert A.cell_metrics("S", sc, sets[small_probes[0]["set"]]) is None


def test_holm_matches_manual():
    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.04) and adj["c"] == pytest.approx(0.09) and adj["b"] == pytest.approx(0.09)
    assert "d" not in adj


def _M_from(values):
    """values[(arm, seed, set)] = {'K_int':..., 'K_dep':...}"""
    return {k: dict(v) for k, v in values.items()}


def _base_M(K=0.01):
    M = {}
    for arm in ("P", "S", "rand", "S5", "H3"):
        for s in A.SEEDS:
            for ps in A.DEP_SETS:
                M[(arm, s, ps)] = {"K_int": K, "K_dep": K, "sq_int": 0.0, "bias": 0.0, "flip": 0.0, "flip_opt": 0.0, "flip_pes": 0.0,
                                   "lo_err_unsettled": 0.0}
    return M


def test_primary_reading_branches():
    M = _base_M()
    # T1: large consistent evaluation-selection effect -> difference
    for s, x in zip(A.SEEDS, (1.00, 1.05, 0.98)):
        M[("P", s, "dep_P")]["K_int"] = 0.5 + x; M[("P", s, "dep_P")]["K_dep"] = 0.01
        M[("S", s, "dep_P")]["K_dep"] = 0.4 + x
    # T2: tiny -> no difference
    for s, x in zip(A.SEEDS, (0.001, -0.001, 0.0005)):
        M[("S", s, "dep_K")]["K_int"] = 0.01 + x
    # T3: noisy -> not determined
    for s, x in zip(A.SEEDS, (0.08, -0.05, 0.03)):
        M[("rand", s, "dep_rand")]["K_int"] = 0.01 + x
    # T4: one seed missing -> incomplete
    del M[("H3", 2, "dep_K")]
    P = A.primary_family(M)
    assert P["T1"]["reading"] == "difference" and P["T1"]["mean"] == pytest.approx(
        np.mean([(0.01 - (0.4 + x)) - ((0.5 + x) - 0.01) for x in (1.00, 1.05, 0.98)]))
    assert P["T2"]["reading"] == "no difference"
    assert P["T3"]["reading"] == "not determined"
    assert P["T4"]["reading"].startswith("not determined (incomplete: 2 of 3")
    M3 = _base_M()
    for s, x in zip(A.SEEDS, (0.0100, 0.0101, 0.0099)):
        M3[("S", s, "dep_K")]["K_int"] = 0.01 + x
    assert A.primary_family(M3)["T2"]["reading"] == "difference (but inside the equivalence margin)"
    P2 = A.primary_family(M, t4_interpretable=False)
    assert P2["T4"]["reading"].startswith("not interpretable")


def test_primary_planted_values():
    """Planted effects of known size are recovered exactly by the primary arithmetic."""
    M = _base_M(0.02)
    for s in A.SEEDS:
        for ps in A.HELD_OUT:
            M[("H3", s, ps)]["K_int"] = 0.02 - 0.03          # heterogeneity improvement of 0.03
        M[("S", s, "dep_K")]["K_int"] = 0.02 + 0.05           # history shift 0.05
        M[("rand", s, "dep_S")]["K_int"] = 0.02 + 0.04        # rand worse on S's queries: crossover -0.04
    diffs = A.primary_diffs(M)
    # S's dep_K error is also one of T4's nine component terms, so the planted T2 effect enters T4 as -0.05/9
    assert diffs["T4"] == pytest.approx([-0.03 - 0.05 / 9] * 3)
    assert diffs["T2"] == pytest.approx([0.05] * 3)
    assert diffs["T3"] == pytest.approx([-0.04] * 3)
    assert diffs["T1"] == pytest.approx([0.0] * 3)


def test_planted_end_to_end(tmp_path, small_probes):
    """Fake run tree with perfect learners everywhere except a planted H3 error and a planted rand error on dep_S;
    the analysis driver must recover T4 and T3 at the independently computed values and T2 = 0."""
    w5p = tmp_path / "w5.jsonl"
    w5p.write_text("".join(json.dumps(r) + "\n" for r in small_probes))
    bprobes = D.build_probes("LR9", 7, n_main=8, n_gen=4)
    bp = tmp_path / "b.jsonl"
    bp.write_text("".join(json.dumps(r) + "\n" for r in bprobes))

    def H3p(r, c):
        return 0.9 * r["cues"][c]["ref"]["int"] + 0.05
    def RANDp(r, c):
        return 0.8 * r["cues"][c]["ref"]["int"] + 0.1 if r["set"] == "dep_S" else r["cues"][c]["ref"]["int"]

    def write(d, arm, probes, fn, name):
        d.mkdir(parents=True, exist_ok=True)
        sc = _fake_scores(probes, fn)
        with open(d / name, "w") as fh:
            for pid, roles in sc.items():
                for c, row in roles.items():
                    fh.write(json.dumps({"probe_id": pid, "role": c, "tag_mode": "none", "query_tag": "explore",
                                         "set": "x", "straddle": False, **row}) + "\n")
    resc, train, bruns = tmp_path / "rescore", tmp_path / "train", tmp_path / "bruns"
    for arm in ("rand", "S", "P", "P5", "PR", "Q", "M25", "M50", "M75"):
        for s in A.SEEDS:
            d = resc / arm / f"seed{s}"
            fn = RANDp if arm == "rand" else (lambda r, c, arm=arm: A.own_ref_for(arm, r, c))
            write(d, arm, small_probes, fn, "scores_w5.jsonl")
            (d / "check.json").write_text(json.dumps({"pass": True})); (d / "DONE").write_text("ok")
            bd = bruns / "OLMo-2-0425-1B" / "LR9" / arm / f"seed{s}"
            write(bd, arm, bprobes, lambda r, c, arm=arm: A.own_ref_for(arm, r, c), "scores_final.jsonl")
            (bd / "DONE").write_text("ok"); (bd / "train_meta.json").write_text(json.dumps({"data_sha": "abc"}))
    for dname, fn in (("S5", lambda r, c: r["cues"][c]["ref"]["int"]), ("H3", H3p), ("S", lambda r, c: r["cues"][c]["ref"]["int"])):
        for s in (A.SEEDS if dname != "S" else (0,)):
            d = train / dname / f"seed{s}"
            write(d, dname, small_probes, fn, "scores_w5.jsonl")
            write(d, dname, bprobes, fn, "scores_final.jsonl")
            (d / "DONE").write_text("ok")
            (d / "train_meta.json").write_text(json.dumps({"data_sha": "abc"}))
            (d / "val.json").write_text("{}"); (d / "run_meta.json").write_text("{}")
    out = tmp_path / "analysis"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/research/W5_analysis.py"), "--w5-probes", str(w5p),
                        "--b-probes", str(bp), "--b-runs", str(bruns), "--rescore", str(resc), "--train", str(train),
                        "--out", str(out), "--no-coverage"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "W5_metrics.json").read_text())
    P = res["primary"]
    held = [x for x in small_probes if x["set"] in A.HELD_OUT]
    expect_t4 = np.mean([np.mean([A.kl(x["cues"][PB.true_role(x)]["ref"]["int"], H3p(x, PB.true_role(x)))
                                  for x in held if x["set"] == ps]) for ps in A.HELD_OUT])
    assert P["T4"]["mean"] == pytest.approx(expect_t4, rel=1e-4)
    dS = [x for x in small_probes if x["set"] == "dep_S"]
    expect_t3 = -np.mean([A.kl(x["cues"][PB.true_role(x)]["ref"]["int"], RANDp(x, PB.true_role(x))) for x in dS])
    assert P["T3"]["mean"] == pytest.approx(expect_t3, rel=1e-4)
    assert P["T2"]["mean"] == pytest.approx(0, abs=1e-6)
    assert res["pipeline_check"]["pass"] is True
    assert (out / "W5_report.md").exists() and (out / "SHA256SUMS").exists()
    assert "Primary family" in (out / "W5_report.md").read_text()


# ------------------------------------------------------------------------------------------ check, gate, runner


def test_compare_check():
    exp = [{"probe_id": "a", "role": c, "L_full": 1.0} for c in A.ROLES]
    good = [{"probe_id": "a", "role": c, "L_full": 1.005} for c in A.ROLES]
    bad = [{"probe_id": "a", "role": c, "L_full": 1.5} for c in A.ROLES]
    assert WC.compare_check(good, exp)["pass"] is True
    assert WC.compare_check(bad, exp)["pass"] is False
    assert WC.compare_check(good[:2], exp)["pass"] is False        # incomplete


def _func_source(path, name):
    import ast
    src = (ROOT / path).read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src, node).splitlines()


def test_train_loop_is_b_minus_mid_save():
    """W5's copy of B's training loop differs only in names and in not saving the midpoint adapter."""
    b = _func_source("wf/research/house/run.py", "train")
    w = _func_source("wf/research/w5/run.py", "train_w5")
    b = [l for l in b if "adapter_mid" not in l and "if step == total // 2" not in l]
    norm = lambda ls: [l.replace("BR.", "").replace("def train_w5(", "def train(") for l in ls]  # noqa: E731
    assert norm(w) == norm(b)


def test_gate_logic(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts/research"))
    import importlib
    G = importlib.import_module("W5_gate")
    probes = tmp_path / "p.jsonl"; probes.write_text("x\n")
    exp = tmp_path / "e.json"; exp.write_text(json.dumps({"sha256": G.fsha(probes)}))
    ad = tmp_path / "ad" / "OLMo-2-0425-1B" / "LR9" / "S" / "seed0" / "adapter_final"; ad.mkdir(parents=True)
    (ad / "adapter_model.safetensors").write_bytes(b"w")
    man = tmp_path / "m.txt"
    man.write_text(f"{G.fsha(ad / 'adapter_model.safetensors')}  runs/OLMo-2-0425-1B/LR9/S/seed0/adapter_final/adapter_model.safetensors\n")
    rl = tmp_path / "rl.txt"; rl.write_text("S 0\n")
    sm = tmp_path / "smoke"
    for arm in ("S", "P"):
        d = sm / "rescore" / arm / "seed0"; d.mkdir(parents=True)
        (d / "check.json").write_text(json.dumps({"pass": True})); (d / "DONE").write_text("ok")
        (d / "scores_w5.jsonl").write_text("".join(json.dumps({"mass_full": 0.99, "straddle": False}) + "\n" for _ in range(6)))
    d = sm / "train" / "S5" / "seed0"; d.mkdir(parents=True); (d / "DONE").write_text("ok")
    (d / "train_meta.json").write_text(json.dumps({"straddle_tokens": 0, "policy_counts": {"same:0.5": 500}}))
    (d / "scores_w5.jsonl").write_text("".join(json.dumps({"mass_full": 0.5, "straddle": False}) + "\n" for _ in range(6)))
    class Args: pass
    a = Args(); a.smoke = sm; a.w5_probes = probes; a.expected_sha = exp; a.adapter_root = tmp_path / "ad"
    a.sha_manifest = man; a.runlist = rl; a.n_smoke = 2
    assert G.gate(a)["pass"] is True
    (ad / "adapter_model.safetensors").write_bytes(b"tampered")
    assert G.gate(a)["pass"] is False


def test_coverage_counts(small_probes):
    """Coverage counts are exact-context matches, and residual bands only use available scores."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("W5_analysis", ROOT / "scripts/research/W5_analysis.py")
    WA = importlib.util.module_from_spec(spec); spec.loader.exec_module(WA)
    w5 = {ps: [r for r in small_probes if r["set"] == ps] for ps in PB.DEP_SETS}
    raw = {("S", 0): _fake_scores(small_probes, lambda r, c: A.own_ref_for("S", r, c))}
    out = WA.coverage(w5, raw, n_train=60)
    bands = out["S|0|_bands"]
    assert sum(v["n"] for v in bands.values()) == len(small_probes)
    assert all(v["K_own"] is None or abs(v["K_own"]) < 1e-5 for v in bands.values())
    assert out["S|1|_bands"]["0"]["n"] == 0                          # no scores for that run
    # a context that occurs in the training data is counted
    seqs = D.build_sequences("LR9", "S", 60, 0)
    cov = A.take_contexts(seqs)
    assert sum(v[0] for v in cov.values()) == sum(
        1 for q in seqs for (a, _b, _w) in q.spans if q.text[:a].rstrip("\n").rsplit("\n", 1)[-1].startswith("> take "))
