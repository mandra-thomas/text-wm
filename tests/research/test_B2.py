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


def plant(tmp, probes, g_settled, seeds, g_und=None, noise=0.05, bad=(), rng_seed=0, mass=0.999):
    """Write run folders whose log-odds have known goal effects. g_settled[arm][type] is the settled goal effect in
    nats (or a {gen: value} dict); g_und[arm] multiplies the exact legitimate effect on unsettled int probes."""
    rng = np.random.default_rng(rng_seed)
    g_und = g_und or {}
    for gen in A.GENS:
        ps = [p for p in probes if p["gen"] == gen]
        for arm in A.ARMS:
            for s in seeds:
                d = tmp / A.BASE / gen / arm / f"seed{s}"
                d.mkdir(parents=True)
                eff = {}
                for t in A.ALL_TYPES:
                    v = g_settled.get(arm, {}).get(t, 0.0)
                    eff[t] = (v[gen] if isinstance(v, dict) else v) + rng.normal(0, noise)
                scale = g_und.get(arm, 1.0) + rng.normal(0, noise * 0.2)
                with open(d / "scores_final.jsonl", "w") as f:
                    for p in ps:
                        for role, c in p["cues"].items():
                            key = A.OWN_SET[arm][1]
                            ref = c["ref"][key]
                            L = -8.0 if ref <= 0 else (8.0 if ref >= 1 else A.logit(ref))
                            if p["set"] == "bal":
                                L += eff[p["b2_type"]] if role == "aligned" else 0.0
                            elif p["set"] == "int" and not p["determined"]:
                                o, n = A.logit(p["cues"]["other"]["ref"]["int"]), A.logit(c["ref"]["int"])
                                L = n if role != "aligned" else o + scale * (n - o)
                            if (gen, arm, s) in bad:
                                L = -L
                            f.write(json.dumps({"probe_id": p["probe_id"], "set": p["set"], "role": role,
                                                "tag_mode": "none", "query_tag": "explore", "L_full": L,
                                                "mass_full": mass, "straddle": False}) + "\n")
                (d / "DONE").write_text("ok\n")
    pf = tmp / "probes.jsonl"
    pf.write_text("".join(json.dumps(p) + "\n" for p in probes))
    return tmp, pf


def readings(root, pf):
    res = A.analyse(root, str(pf))
    return res, {t["id"]: t for t in res["primary"]}


def test_planted_effects_recovered_and_readings(tmp_path, probes):
    g = {"P": {"retry": 2.0, "locked": 0.0, "carried": {"LR1": -3.0, "LR9": 3.0}},
         "S": {"retry": 0.0, "locked": 0.0, "carried": 0.0}}
    root, pf = plant(tmp_path, probes, g, range(3, 11))
    res, t = readings(root, pf)
    assert all(r["competence"]["valid"] for r in res["runs"].values())
    assert t[1]["reading"] == "difference" and t[1]["mean"] == pytest.approx(2.0, abs=0.1)
    assert t[4]["reading"] == "difference" and t[4]["mean"] == pytest.approx(2.0, abs=0.1)
    assert t[2]["reading"] == "no difference"            # zero effect, tight
    assert t[3]["reading"] == "generator-dependent"
    assert t[7]["reading"] == "no difference"            # Q keeps legitimate use
    assert "no difference" in A.report(dict(res, code_commit="x"))


def test_not_determined_difference_and_q_loss(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 0.3}}, range(3, 9), g_und={"Q": 0.0}, noise=0.9, rng_seed=1)
    _, t = readings(root, pf)
    assert t[1]["reading"] == "not determined"
    sub = tmp_path / "q"; sub.mkdir()
    root, pf = plant(sub, probes, {}, range(3, 9), g_und={"Q": 0.0})
    _, t = readings(root, pf)
    assert t[7]["reading"] == "difference" and t[7]["mean"] < 0      # Q loses legitimate use


def test_too_few_seeds_is_not_computed_and_family_stays_seven(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 2.0}}, range(3, 6))
    res, t = readings(root, pf)
    assert len(res["primary"]) == 7 and all(x["reading"] == "not computed" for x in t.values())


def test_competence_excludes_only_bad_runs_and_reports_them(tmp_path, probes):
    root, pf = plant(tmp_path, probes, {"P": {"retry": 2.0}}, range(3, 9), bad={("LR9", "PR", 4)})
    res, t = readings(root, pf)
    assert list(res["invalid_runs"]) == ["LR9|PR|4"]
    assert t[1]["n"] == 5 and t[4]["n"] == 6
    assert {x["id"]: x["n"] for x in res["primary_all_completed_runs"]}[1] == 6


def test_gate_pass_expand_and_fail(tmp_path, probes):
    (tmp_path / "a").mkdir()
    root, pf = plant(tmp_path / "a", probes, {}, A.STAGE1_SEEDS, noise=0.02)
    pr = A.load_probes(pf)
    m = {"settled": A.MARGIN_NATS, "legit": A.legit_margin(pr)}
    g = A.gate(A.collect_runs(root, pr, A.STAGE1_SEEDS), m)
    assert g["pass"] and not g["expand"] and g["run_seeds_stage2"] == []
    (tmp_path / "b").mkdir()
    root, pf = plant(tmp_path / "b", probes, {}, A.STAGE1_SEEDS, noise=0.8)
    g = A.gate(A.collect_runs(root, pr, A.STAGE1_SEEDS), m)
    assert g["pass"] and g["expand"] and g["n_total"] == 12 and g["run_seeds_stage2"] == list(A.STAGE2_SEEDS)
    (tmp_path / "c").mkdir()
    root, pf = plant(tmp_path / "c", probes, {}, A.STAGE1_SEEDS, bad={("LR1", "P", 3), ("LR1", "P", 4)})
    g = A.gate(A.collect_runs(root, pr, A.STAGE1_SEEDS), m)
    assert not g["pass"] and not g["expand"] and g["reason"] == "competence"
    g = A.gate({}, m)                                   # stage 1 never ran
    assert not g["pass"]


def test_gate_reads_spread_not_means(tmp_path, probes):
    """Adding any constant to an arm's settled effect leaves the gate's decision unchanged."""
    pr = {p["probe_id"]: p for p in probes}
    m = {"settled": A.MARGIN_NATS, "legit": A.legit_margin(pr)}
    out = []
    for name, v in (("z", 0.0), ("big", 4.0)):
        (tmp_path / name).mkdir()
        root, _ = plant(tmp_path / name, probes, {"P": {"retry": v, "locked": v}}, A.STAGE1_SEEDS, noise=0.4)
        g = A.gate(A.collect_runs(root, pr, A.STAGE1_SEEDS), m)
        out.append((g["n_total"], {k: round(x, 9) for k, x in g["stage1_sd"].items()}))
    assert out[0] == out[1]


def test_power_function_matches_simulation_and_never_nan():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.44, (20000, 12))
    t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(12))
    tc = A.stats.t.ppf(1 - 0.05 / 14, 11)
    assert A.power_diff(12, 0.5, 0.44, 0.05 / 7) == pytest.approx((abs(t) > tc).mean(), abs=0.02)
    for sd in (1e-3, 0.05, 0.5, 5):
        for n in range(3, 15):
            assert 0 <= A.power_diff(n, 0.5, sd, 0.05 / 7) <= 1
    ns = [A.n_needed("settled", sd, 0.16) for sd in (0.05, 0.1, 0.2, 0.4, 0.8)]
    assert ns == sorted(ns)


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
