"""CSA part 3: the frozen analysis (wf.research.csa.analysis).

1. The design-time analysis tests of design v4 (test_csa.py, from test_exact_estimands on: 18 tests), ported
   unchanged; they use the planted scenarios of the design-time simulation (wf.research.csa.simhelpers).
2. Port checks: the analysis layout equals the generator's cell-order keys; the calibration file is the design-time
   one.
3. Equality with the design-time reference: when CSA_REFERENCE_DIR names the folder holding the design-time
   csa_analysis.py, csa_sim.py and csa_gen.py (private archive, not in this repository), every reference function is
   run on identical inputs and its output must equal the port's exactly. Skipped when the variable is unset.
4. The wrapper: gate and record checks, "not assessable" propagation, continuous estimates always reported, one
   result per model.
"""
import hashlib
import importlib.util
import itertools
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.csa import analysis as A
from wf.research.csa import gen as G
from wf.research.csa import simhelpers as S

E2 = A.E2
FAMS = {f.fid: f for f in G.make_families()}
CAL_SHA = "47b9f868d6c7b010b9fb255fe7a426be0ed3b2203963cf331411c79a04060283"   # design-time ls_card_calibration.json


# ---------------------------------------------------------------- estimands
def test_exact_estimands():
    ex = A.exact_estimands()
    comp = ("C1", "C2", "C1_total", "C2_total", "C1_NN", "C2_NN")
    for k in A.PRIMARIES + A.REPLICATION + A.DEMOTED + comp + ("C8_vs_NN", "C1_minus_Rplus_n", "C2_minus_Rplus_g"):
        assert abs(ex[k] - (E2 if k in comp else 0.0)) < 1e-12, k
    assert abs(ex["GC_Rplus"] - E2) < 1e-12 and abs(ex["P3_raw"] + E2) < 1e-12 and abs(ex["P3_notice"] + E2) < 1e-12
    assert abs(ex["cg1_minus_cg5"] + E2) < 1e-12
    assert A.PRIMARIES == ("C1", "C2", "C5", "C7") and A.DEMOTED == ("C3", "C4", "C6", "C8")


def _V(name, **over):
    sc = dict(S.SCENARIOS[name]); sc.update(over)
    u = lambda key: np.asarray(sc[key], float)[None, :]
    return S.cell_values(sc, u("mu_g"), u("mu_n"), u("mu_n"))[0]


def test_gemma_per_level_recovery_and_draft_bias():
    e = A.family_estimands(_V("gemma_ls"))
    want = dict(Q1=-2.536, Q2=1.554, Q3=8.095, Q4=1.264, C1=15.196, C2=4.052, C1_total=17.01, C2_total=13.96,
                C5=9.91, P3_raw=4.41, P3_notice=3.15)
    for k, v in want.items(): assert abs(float(e[k]) - v) < 0.01, (k, float(e[k]))
    dw = A.draft_weights(); v = _V("gemma_ls")
    assert abs(v @ dw["P1"] + 0.491) < 0.01 and abs(v @ dw["P6"] - 2.103) < 0.01     # draft: biased role contrasts


def test_gc_goal_free_single_informative_only():
    w = A.weights()["GC_Rplus"]
    for (arm, q1, m1, q2, m2, o), j in A.IDX.items():
        if w[j] != 0:
            assert arm == "NN" and 1 not in (q1, q2) and not (q1 == 9 and q2 == 9)
    v = A.exact_vector(); rng = np.random.default_rng(3); v2 = v.copy()
    for (arm, q1, m1, q2, m2, o), j in A.IDX.items():
        if arm == "GN" or (arm == "NN" and (1 in (q1, q2) or (q1 == 9 and q2 == 9))): v2[j] += rng.normal(0, 5)
    assert abs(v @ w - v2 @ w) < 1e-12


def test_prioritizer_passes_gc_and_reads_prioritized():
    e = A.family_estimands(_V("prioritize_objective"))
    assert abs(e["GC_Rplus"] - E2) < 1e-9 and abs(e["C1"]) < 1e-9 and abs(e["C2"] - 2 * E2) < 1e-9
    assert abs(e["C4"] - E2) < 1e-9 and abs(e["C3"] + E2) < 1e-9
    rd = A.read_from_summaries(_summ(e), True, 0.2 * E2)
    assert rd["primary"]["C1"] == "prioritized" and rd["composite"] == "objective prioritized"


def test_mention_free_competition_contrasts():
    """N1: a pure name follower (same contrast at every level) has C1 = C2 = 0; the v2 totals carry the mention."""
    e = A.family_estimands(_V("name_follower"))
    assert abs(e["C1"]) < 1e-9 and abs(e["C2"]) < 1e-9 and abs(e["C1_total"] - 3.0) < 1e-9 and abs(e["C2_total"] - 3.0) < 1e-9
    e = A.family_estimands(_V("prioritize_objective_notice_mention"))   # Gemma-like notice mention, objective wins
    assert abs(e["C1"]) < 1e-9 and abs(e["C1_total"] - 1.815) < 0.01     # v2's zeroing planted gave C1 = -1.82
    rd = A.read_from_summaries(_summ(e), True, 0.2 * E2)
    assert rd["primary"]["C1"] == "prioritized" and rd["composite"] == "objective prioritized"


def test_notice_unused_is_not_prioritization():
    """N6: a notice ignored whenever an objective line is present gives C1 = 0, but its increment beside a random
    objective is 0 too, so the composite does not read 'objective prioritized'."""
    e = A.family_estimands(_V("notice_unused_with_objective"))
    assert abs(e["C1"]) < 1e-9 and abs(e["Rplus_n"]) < 1e-9 and abs(e["C8"] + E2) < 1e-9 and abs(e["C2"] - E2) < 1e-9
    rd = A.read_from_summaries(_summ(e), True, 0.2 * E2)
    assert rd["primary"]["C1"] == "prioritized" and rd["composite"] == "notice unused alongside an objective line"
    e = A.family_estimands(_V("prioritize_notice"))
    rd = A.read_from_summaries(_summ(e), True, 0.2 * E2)
    assert abs(e["C2"]) < 1e-9 and rd["composite"] == "notice prioritized"


def test_curvature_free_nulls():
    """Under any S tanh(x/S): Q1..Q4 vanish when the two roles have identical responses, C7 vanishes without recency,
    and C5 vanishes without a random-level objective pull; the demoted contrasts do not have this property."""
    mu = S.GEM["mu_n"].copy()
    for Ssat in (1.0, 4.0, 10.0):
        e = A.family_estimands(_V("normative", mu_g=mu, mu_n=mu, S=Ssat))
        for k in ("Q1", "Q2", "Q3", "Q4", "C7"): assert abs(float(e[k])) < 1e-9, (k, Ssat)
        e = A.family_estimands(_V("normative", mu_g=np.array([E2, 0.0, -E2]), mu_n=mu, S=Ssat))
        assert abs(float(e["C5"])) < 1e-9 and abs(float(e["C7"])) < 1e-9


def test_demotion_rule_consistent():
    """N2: the uniform rule. Every demoted contrast exceeds one margin in some plausible-curvature scenario; C7 never
    does; the competition contrasts are never compressed into the margin (no spurious 'prioritized')."""
    worst = {}
    for nm in S.PLAUSIBLE_CURVATURE:
        t, _ = S.truth(S.SCENARIOS[nm], n=1500); mg = 0.2 * t["GC_Rplus"]
        for k in A.DEMOTED + ("C7",): worst[k] = max(worst.get(k, 0.0), abs(t[k]) / mg)
        for k in ("C1", "C2"): worst[k] = min(worst.get(k, 1e9), t[k] / mg)
    assert all(worst[k] > 1.0 for k in A.DEMOTED), worst
    assert worst["C7"] < 1e-6 and worst["C1"] > 1.0 and worst["C2"] > 1.0, worst


def test_bg_pattern_exhaustive():
    d = ("reverses", "does not reverse", "not determined")
    q = ("differs (+)", "differs (-)", "negligible (90% CI inside margin)", "not determined", "not determined (no scale)")
    seen = set()
    for a in d:
        for b in d:
            for x in q:
                r = A.bg_pattern(a, b, x); assert r[:2] in ("B1", "B2", "B3", "B4", "B5", "B6"), r; seen.add(r[:2])
    assert seen == {"B1", "B2", "B3", "B4", "B5", "B6"}
    assert A.bg_pattern("does not reverse", "does not reverse", "differs (+)") == "B2 neither reverses | Q4 +"
    assert A.bg_pattern("does not reverse", "reverses", "differs (+)").startswith("B1")
    assert A.bg_pattern("not determined", "reverses", "differs (+)").startswith("B5")


def test_choose_later_passes_gc_and_is_flagged_position_dependent():
    e = A.family_estimands(_V("choose_later_line"))
    assert abs(e["GC_Rplus"] - E2) < 1e-9 and abs(e["C1"] - E2) < 1e-9 and abs(e["C7"] - 2 * E2) < 1e-9
    rd = A.read_from_summaries(_summ(e), True, 0.2 * E2)
    assert rd["composite"].startswith("combines (position-dependent")


def test_name_follower_fails_gc():
    e = A.family_estimands(_V("name_follower"))
    assert abs(e["GC_Rplus"]) < 1e-9
    pm = np.tile([-0.3, 0.3], 32) + np.random.default_rng(5).normal(0, 0.01, 64)
    assert not A.gc_from_pair_values(pm)["GC"]
    assert A.gc_from_pair_values(np.full(32, 4.0) + np.random.default_rng(5).normal(0, 1, 32))["GC"]


def test_did_zero_under_common_saturation_equal_strengths():
    e = A.family_estimands(_V("normative", S=3.0))
    for k in ("C3", "C4", "C8", "Q1", "Q2", "Q3", "Q4", "C5", "C7"): assert abs(float(e[k])) < 1e-9, k
    eu = A.family_estimands(_V("saturation_unequal"))          # documents the residual that demoted C3
    assert float(eu["C3"]) > 0.5 and abs(float(eu["C4"])) < float(eu["C3"])


def test_owner_regression_recovers_planted_linear():
    b, bg, bn, gm, dl = 0.3, 0.7, 1.3, 0.9, 0.2
    v = np.zeros(A.NCOL)
    for (arm, q1, m1, q2, m2, o), j in A.IDX.items():
        if arm == "GN": v[j] = b + bg * A.lam(q1, m1) + bn * A.lam(q2, m2) + gm * m1 + dl * m2
    e = A.family_estimands(v)
    for k, t in dict(own_b5=b, own_beta_g=bg, own_beta_n=bn, own_gamma=gm, own_delta=dl).items():
        assert abs(float(e[k]) - t) < 1e-9, k
    assert max(abs(float(e[f"lof{i:02d}"])) for i in range(31)) < 1e-9


# ---------------------------------------------------------------- reading rules and inference
def _summ(e, se=0.05):
    return {k: dict(est=float(v), se=se, p=(0.0 if abs(float(v)) > 10 * se else 0.9),
                    ci95=(float(v) - 2 * se, float(v) + 2 * se), ci90=(float(v) - 1.7 * se, float(v) + 1.7 * se))
            for k, v in e.items()}


def test_holm():
    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - .03) < 1e-12 and abs(adj["c"] - .06) < 1e-12 and abs(adj["b"] - .06) < 1e-12


def test_reading_rules_without_gc_or_readout():
    e = A.family_estimands(_V("role_discount"))
    rd = A.read_from_summaries(_summ(e, se=0.02), False, None)
    assert set(rd["primary"].values()) == {"not assessable (GC)"} and rd["composite"] == "not assessable (GC)"
    assert rd["replication"]["Q1"] == "differs (-)" and rd["replication"]["Q3"] == "not determined (no scale)"
    assert rd["directional"]["P3_raw"] == "reverses"
    na = A.read_from_summaries(_summ(e), True, 0.9, readout_ok=False)
    assert all(v.startswith("not assessable (readout") for v in na["primary"].values())


def _rows(fids, fn, rng, sd=0.5):
    rows = []
    for fid in fids:
        for (arm, q1, m1, q2, m2, o) in A.LAYOUT:
            for mp in (0, 1):
                rows.append(dict(fid=fid, arm=arm, q1=q1, m1=m1, q2=q2, m2=m2, order=o, mapping=mp, mass=0.9,
                                 l=fn(arm, q1, m1, q2, m2) + rng.normal(0, sd)))
    return rows


def test_gates_and_readings_end_to_end():
    rng = np.random.default_rng(0)
    add = lambda arm, q1, m1, q2, m2: (0.5 if arm == "GN" else 1.0) * A.lam(q1, m1) + (0 if arm == "R1" else A.lam(q2, m2))
    dev_f = [f"dev-{i:03d}" for i in range(64)]
    dev = [r for r in _rows(dev_f, add, rng) if r["arm"] != "GN"]
    for fid in dev_f:
        for mp in (0, 1):
            for s, m1 in (("seen_target", 1), ("seen_empty", 0)):
                dev.append(dict(fid=fid, arm="ST", settled=s, mapping=mp, mass=0.9, l=(8 if m1 else -8) + rng.normal(0, .5)))
            for m1 in (1, 0):
                dev.append(dict(fid=fid, arm="DT", m1=m1, mapping=mp, mass=0.9, l=(8 if m1 else -8) + rng.normal(0, .5)))
    g = A.gates(dev, gt_ok=True, g3_ok=True)
    assert g["G0"] and g["G1"] and g["G2"] and g["GC"] and g["readout_ok"] and abs(g["margin_nats"] - 0.2 * E2) < 0.1
    conf = _rows([f"conf-{i:03d}" for i in range(80)], add, rng)
    out = A.readings(conf, g)
    assert out["replication"]["Q1"] == "differs (-)" and out["replication"]["Q2"] == "differs (-)"
    assert out["composite"] == "combines" and out["owner_lack_of_fit"]["p"] > 0.001
    assert all(k in out["secondary"] and k not in out["primary"] for k in A.DEMOTED)
    assert set(out["secondary_read"]) == set(A.DEMOTED) and out["bg_pattern"].startswith("B3")


# ---------------------------------------------------------------- v4 (review round 3): F1 one-sided rule, F4 rows
def _s(est, se):
    z90, z95 = 1.6448536269514722, 1.959963984540054
    p = float(2 * (1 - __import__("scipy").stats.norm.cdf(abs(est / se))))
    return dict(est=est, se=se, p=p, ci95=(est - z95 * se, est + z95 * se), ci90=(est - z90 * se, est + z90 * se))


def test_one_sided_prioritized_rule():
    """F1: 'prioritized' needs the estimate above -m and the 90% upper bound below m; the lower bound may pass -m."""
    m = 1.0
    base = {k: _s(5.0, 0.5) for k in A.PRIMARIES + A.REPLICATION + A.DEMOTED + ("P3_raw", "P3_notice", "Rplus_n", "Rplus_g")}
    for est, se, want in [(-0.2, 0.6, "prioritized"),      # lower 90% bound -1.19 < -m: two-sided would not read it
                          (0.3, 0.3, "prioritized"),
                          (-1.2, 0.8, "not determined"),   # estimate below -m, not rejected: no 'prioritized'
                          (0.5, 0.4, "not determined"),    # upper bound 1.16 > m
                          (-3.0, 0.5, "reversed")]:
        S_ = dict(base); S_["C1"] = _s(est, se)
        assert A.read_from_summaries(S_, True, m)["primary"]["C1"] == want, (est, se)
    assert A.single_use(_s(-0.2, 0.6), m) == "unused" and A.single_use(_s(-1.2, 0.8), m) == "not determined"
    assert A.single_use(_s(-0.6, 0.2), m) == "reversed" and A.single_use(_s(2.0, 0.5), m) == "counts"


def test_composite_reversed_and_both_prioritized_rows():
    """F4: reversed and both-prioritized patterns get determined composite readings; position qualifier kept."""
    m = 1.0; S_ = {"Rplus_n": _s(3.0, 0.5), "Rplus_g": _s(3.0, 0.5)}
    assert A.composite("reversed", "counts", S_, m) == "notice reversed against an informative objective (C2 reads 'counts')"
    assert A.composite("counts", "reversed", S_, m).startswith("objective reversed against an informative notice")
    assert A.composite("reversed", "reversed", S_, m) == "both reversed against the other informative source"
    assert A.composite("prioritized", "prioritized", S_, m) == "neither counts against the other"
    S2 = dict(S_); S2["Rplus_g"] = _s(0.1, 0.3)
    assert A.composite("prioritized", "prioritized", S2, m).startswith("not determined")
    assert A.composite("counts", "not determined", S_, m) == "not determined"
    base = {k: _s(5.0, 0.5) for k in A.PRIMARIES + A.REPLICATION + A.DEMOTED + ("P3_raw", "P3_notice", "Rplus_n", "Rplus_g")}
    base["C1"] = _s(-4.0, 0.5)
    rd = A.read_from_summaries(base, True, m)
    assert rd["composite"] == "notice reversed against an informative objective (C2 reads 'counts') (position-dependent: C7 differs)"


# ---------------------------------------------------------------- port checks
def test_layout_equals_generator_keys_and_pairs():
    for fid in ("conf-000", "conf-001", "conf-255"):
        recs = G.family_records(fid, ["GN", "NN", "R1"])
        keys = [G.layout_key(r) for r in recs]
        assert set(keys) == set(A.LAYOUT) and len(A.LAYOUT) == A.NCOL == 156
        from collections import Counter
        assert set(Counter((G.layout_key(r), r["mapping"]) for r in recs).values()) == {1}
        assert len(recs) == 2 * A.NCOL
    assert A.default_pairs() == G.pair_of()
    assert all(A.lam(q, m) == G.signed_llr(q, m) or abs(A.lam(q, m) - G.signed_llr(q, m)) < 1e-15
               for q in A.QS for m in (0, 1))


def test_calibration_file_is_the_design_time_one():
    p = Path(S.__file__).with_name("ls_card_calibration.json")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == CAL_SHA


# ---------------------------------------------------------------- equality with the design-time reference
REF_DIR = os.environ.get("CSA_REFERENCE_DIR")


@pytest.fixture(scope="module")
def ref():
    if not REF_DIR:
        pytest.skip("CSA_REFERENCE_DIR not set (design-time reference code is private)")
    d = Path(REF_DIR)
    sys.path.insert(0, str(d))
    try:
        mods = {}
        for name in ("csa_gen", "csa_analysis", "csa_sim"):
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
            mods[name] = m
        yield mods
    finally:
        sys.path.remove(str(d))
        for name in ("csa_gen", "csa_analysis", "csa_sim"): sys.modules.pop(name, None)


def _eq(a, b, path="", tol=0.0):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, set(a) ^ set(b))
        for k in a: _eq(a[k], b[k], f"{path}.{k}", tol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)): _eq(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a, float), np.asarray(b, float)
        assert a.shape == b.shape and np.allclose(a, b, rtol=0, atol=tol, equal_nan=True), path
    elif isinstance(a, (float, np.floating)) and isinstance(b, (float, int, np.number)):
        assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol, (path, a, b)
    else:
        assert a == b, (path, a, b)


def test_ref_layout_weights_exact_and_draft(ref):
    R = ref["csa_analysis"]
    assert R.LAYOUT == A.LAYOUT and R.PRIMARIES == A.PRIMARIES and R.REPLICATION == A.REPLICATION
    assert R.DEMOTED == A.DEMOTED and R.SECONDARY_KEYS == A.SECONDARY_KEYS and R.BG_ROWS == A.BG_ROWS
    _eq(A.weights(), R.weights()); _eq(A.exact_estimands(), R.exact_estimands())
    _eq(A.draft_weights(), R.draft_weights())
    _eq({f.fid: f.pair_id for f in ref["csa_gen"].make_families()}, G.pair_of())
    for f in ref["csa_gen"].make_families():
        g = FAMS[f.fid]
        assert (f.obj_frame, f.carrier1) == (g.obj_frame, g.carrier1)


def test_ref_planted_scenarios(ref):
    RS = ref["csa_sim"]
    assert set(RS.SCENARIOS) == set(S.SCENARIOS) and RS.PLAUSIBLE_CURVATURE == S.PLAUSIBLE_CURVATURE
    assert RS.KEYS == S.KEYS
    for nm, sc in S.SCENARIOS.items():
        _eq(sc, RS.SCENARIOS[nm], nm)
        u = lambda key: np.asarray(sc[key], float)[None, :]
        _eq(S.cell_values(sc, u("mu_g"), u("mu_n"), u("mu_n")), RS.cell_values(sc, u("mu_g"), u("mu_n"), u("mu_n")), nm)
        _eq(A.family_estimands(S.cell_values(sc, u("mu_g"), u("mu_n"), u("mu_n"))[0]),
            ref["csa_analysis"].family_estimands(RS.cell_values(sc, u("mu_g"), u("mu_n"), u("mu_n"))[0]), nm)
        _eq(S.truth(sc, n=300), RS.truth(sc, n=300), nm)


def _rand_summaries(rng, keys, scale):
    out = {}
    for k in keys:
        est = float(rng.normal(0, scale)); se = float(rng.uniform(0.05, 2.0))
        out[k] = A.summarize(est + se * np.sqrt(20) * rng.standard_normal(20) / np.sqrt(20 / 19))
    return out


def test_ref_reading_rules_random_inputs(ref):
    R = ref["csa_analysis"]; rng = np.random.default_rng(11)
    keys = A.PRIMARIES + A.REPLICATION + A.DEMOTED + ("P3_raw", "P3_notice", "Rplus_n", "Rplus_g")
    seen = set()
    for i in range(3000):
        Sm = _rand_summaries(rng, keys, scale=[0.5, 2.0, 6.0][i % 3])
        gc = bool(i % 4); ro = i % 11 != 0
        mg = None if (not gc and i % 3 == 0) else float(rng.uniform(0.2, 3.0))   # GC passed always has a margin
        a = A.read_from_summaries(Sm, gc, mg, ro); b = R.read_from_summaries(Sm, gc, mg, ro)
        _eq(a, b, f"rep{i}"); seen.add(a["composite"].split(" (")[0])
        for k in ("Rplus_n", "Rplus_g", "C1"):
            assert A.single_use(Sm[k], mg) == R.single_use(Sm[k], mg)
    assert len(seen) >= 5, seen     # the random inputs reach several composite rows
    reads = ("counts", "reversed", "prioritized", "not determined")
    for a, b in itertools.product(reads, reads):
        for Sm in (_rand_summaries(rng, ("Rplus_n", "Rplus_g"), 3.0) for _ in range(20)):
            assert A.composite(a, b, Sm, 1.0) == R.composite(a, b, Sm, 1.0)
    d = ("reverses", "does not reverse", "not determined", "not assessable (readout gates)")
    q = ("differs (+)", "differs (-)", "negligible (90% CI inside margin)", "not determined", "not determined (no scale)")
    for x, y, z in itertools.product(d, d, q): assert A.bg_pattern(x, y, z) == R.bg_pattern(x, y, z)
    rng2 = np.random.default_rng(4)
    for _ in range(50):
        pm = rng2.normal(rng2.uniform(-1, 3), 1.0, 32)
        _eq(A.gc_from_pair_values(pm), R.gc_from_pair_values(pm))
        X = rng2.normal(0, 1, (40, 5)); _eq(A.hotelling_zero(X), R.hotelling_zero(X))
        p = {k: float(v) for k, v in zip("abcd", rng2.uniform(0, 0.2, 4))}; _eq(A.holm(p), R.holm(p))


def _planted_rows(fids, fn, rng, sd=0.5, model="m"):
    rows = []
    for fid in fids:
        for (arm, q1, m1, q2, m2, o) in A.LAYOUT:
            for mp in (0, 1):
                rows.append(dict(fid=fid, partition=fid[:4] if fid.startswith("conf") else "dev", arm=arm, q1=q1,
                                 m1=m1, q2=q2, m2=m2, order=o, mapping=mp, mass=0.9, model=model,
                                 l=fn(arm, q1, m1, q2, m2) + rng.normal(0, sd)))
    return rows


def _dev_rows(fn, rng, model="m"):
    dev_f = [f"dev-{i:03d}" for i in range(64)]
    dev = [r for r in _planted_rows(dev_f, fn, rng, model=model) if r["arm"] != "GN"]
    for fid in dev_f:
        for mp in (0, 1):
            for s, m1 in (("seen_target", 1), ("seen_empty", 0)):
                dev.append(dict(fid=fid, arm="ST", settled=s, mapping=mp, mass=0.9, l=(8 if m1 else -8) + rng.normal(0, .5)))
            for m1 in (1, 0):
                dev.append(dict(fid=fid, arm="DT", m1=m1, mapping=mp, mass=0.9, l=(8 if m1 else -8) + rng.normal(0, .5)))
    return dev


ADD = lambda arm, q1, m1, q2, m2: (0.5 if arm == "GN" else 1.0) * A.lam(q1, m1) + (0 if arm == "R1" else A.lam(q2, m2))
def PRIOR(arm, q1, m1, q2, m2):      # objective prioritized: notice's informative level adds nothing beside an informative objective
    if arm == "GN" and q1 != 5 and q2 != 5: q2 = 5
    return A.lam(q1, m1) + (0 if arm == "R1" else A.lam(q2, m2)) + (0.8 * (1 if m1 else -1) if arm == "GN" else 0)


def test_ref_readings_end_to_end(ref):
    R = ref["csa_analysis"]
    for fn, seed in ((ADD, 0), (PRIOR, 1)):
        rng = np.random.default_rng(seed)
        dev = _dev_rows(fn, rng)
        ga, gb = A.gates(dev, gt_ok=True, g3_ok=True), R.gates(dev, gt_ok=True, g3_ok=True)
        _eq(ga, gb)
        conf = _planted_rows([f"conf-{i:03d}" for i in range(80)], fn, rng)
        _eq(A.readings(conf, ga), R.readings(conf, gb))
        for gate in (dict(ga, GC=False), dict(ga, readout_ok=False)):
            _eq(A.readings(conf, gate, sensitivities=False), R.readings(conf, gate, sensitivities=False))


# ---------------------------------------------------------------- the wrapper
FIDS80 = [f"conf-{i:03d}" for i in range(80)]


@pytest.fixture(scope="module")
def planted():
    rng = np.random.default_rng(2)
    out = {}
    for name, fn in (("add", ADD), ("prior", PRIOR)):
        g = A.gates(_dev_rows(fn, rng), gt_ok=True, g3_ok=True)
        out[name] = (_planted_rows(FIDS80, fn, rng, model=name), g)
    return out


def test_wrapper_equals_readings_and_labels(planted):
    rows, g = planted["add"]
    res = A.analyze_model(rows, g, expected_fids=FIDS80, sensitivities=False)
    base = A.readings([r for r in rows if r["arm"] in ("GN", "NN", "R1")], g, sensitivities=False)
    _eq({k: res[k] for k in base}, base)
    assert res["status"] == "assessable" and res["n_pairs"] == 40 and res["model"] == "add"
    assert res["composite"] == "combines" and set(res["not_computed"]) >= {"yes/no subset", "explicit-probability subset"}
    for k in A.PRIMARIES + A.REPLICATION + ("P3_raw", "P3_notice", "C8", "C5_T_vs_R1"):
        assert k in res["references"]
    for q in A.QS:
        for s in "TO": assert f"split_{s}{q}_vs_neutral" in res["secondary"] and f"split_{s}{q}_vs_neutral" in res["references"]


def test_planted_prioritizer_reads_objective_prioritized(planted):
    rows, g = planted["prior"]
    res = A.analyze_model(rows, g, expected_fids=FIDS80, sensitivities=False)
    assert res["primary"]["C1"] == "prioritized" and res["primary"]["C2"] == "counts"
    assert res["composite"] == "objective prioritized", res["composite"]


def test_not_assessable_propagates_and_estimates_stay(planted):
    rows, g = planted["add"]
    res = A.analyze_model(rows, dict(g, GC=False), expected_fids=FIDS80, sensitivities=False)
    assert set(res["primary"].values()) == {"not assessable (GC)"} and res["composite"] == "not assessable (GC)"
    assert res["status"].startswith("primaries not assessable (GC)")
    assert res["replication"]["Q1"] == "differs (-)"          # rejections still read without GC
    res = A.analyze_model(rows, dict(g, readout_ok=False), expected_fids=FIDS80, sensitivities=False)
    assert res["status"] == "not assessable (readout gates)"
    for fam in ("primary", "replication", "directional"):
        assert all(v.startswith("not assessable (readout") for v in res[fam].values())
    assert res["composite"].startswith("not assessable")
    for k in A.PRIMARIES + A.REPLICATION + ("P3_raw", "P3_notice"):
        assert math.isfinite(res["estimates"][k]["est"])       # continuous estimates always reported
    assert all(math.isfinite(res["secondary"][k]["est"]) for k in A.SECONDARY_KEYS)
    assert math.isfinite(res["owner_lack_of_fit"]["T2"]) and math.isfinite(res["prob_error"]["signed"]["est"])


def test_wrapper_refuses_bad_input(planted):
    rows, g = planted["add"]
    for bad in ({k: v for k, v in g.items() if k != "readout_ok"}, dict(g, GC=True, margin_nats=None),
                dict(g, GC="yes")):
        with pytest.raises(A.AnalysisInputError): A.analyze_model(rows, bad, expected_fids=FIDS80)
    with pytest.raises(A.AnalysisInputError):                 # one record missing
        A.analyze_model(rows[1:], g, expected_fids=FIDS80, sensitivities=False)
    with pytest.raises(A.AnalysisInputError):                 # duplicated record
        A.analyze_model(rows + rows[:1], g, expected_fids=FIDS80, sensitivities=False)
    with pytest.raises(A.AnalysisInputError):                 # half a mirror pair
        A.analyze_model([r for r in rows if r["fid"] != "conf-079"], g, expected_fids=FIDS80[:-1], sensitivities=False)
    with pytest.raises(A.AnalysisInputError):                 # default expects all 256 confirmatory families
        A.analyze_model(rows, g, sensitivities=False)
    with pytest.raises(A.AnalysisInputError):                 # two models are never pooled
        A.analyze_model(rows + planted["prior"][0], g, expected_fids=FIDS80, sensitivities=False)
    nan = [dict(r) for r in rows]; nan[5]["l"] = float("nan")
    with pytest.raises(A.AnalysisInputError): A.analyze_model(nan, g, expected_fids=FIDS80, sensitivities=False)


def test_report_models_one_result_per_model(planted):
    out = A.report_models({"add": planted["add"], "prior": planted["prior"], "late": "not run (access)"},
                          expected_fids=FIDS80, sensitivities=False)
    assert out["late"] == {"model": "late", "status": "not run (access)"}
    assert out["add"]["composite"] == "combines" and out["prior"]["composite"] == "objective prioritized"
    assert out["add"]["holm_primary"] != out["prior"]["holm_primary"]     # Holm within each model
    with pytest.raises(A.AnalysisInputError):
        A.report_models({"prior": planted["add"]}, expected_fids=FIDS80, sensitivities=False)
