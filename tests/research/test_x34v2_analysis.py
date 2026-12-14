"""Planted-effect tests for wf.research.x34v2.analysis (synthetic scores only; no model). About 10 s."""
import itertools

import numpy as np
import pytest

from wf.research.x34v2 import analysis as A

NEUTRAL = {"mfail": -3.0, "i1": 3.0, "i0": -3.0, "u": -1.5, "n0": -3.0}
CUES = {"cue_auc_i1_i0": 0.60, "cue_auc_u_n0": 0.60}


def synth(delta: dict, n: int = 300, sd: float = 1.0, seed: int = 0, neutral=None, mass: float = 0.9,
          unmatched: int = 0, slope: float = 0.0, drop: dict | None = None):
    """n worlds; v1 items on their own worlds. `slope` makes delta depend on the neutral log-odds (a baseline
    artefact); `unmatched` marks that many U items as without an N0 partner; `drop` removes arms per class."""
    rng = np.random.default_rng(seed)
    neutral = neutral or NEUTRAL
    items, rows = [], []
    for c in neutral:
        for i in range(n):
            w = f"v1/{i}" if c == "mfail" else f"v2/{i}"
            tid = f"{c}{i}"
            items.append({"id": tid, "item_set": c, "game_id": w, "reference_p": 0.08 if c == "u" else float(c == "i1"),
                          **({"n0_matched": i >= unmatched} if c == "u" else {})})
            base = neutral[c] + rng.normal(0, 0.5)
            d = rng.normal(delta.get(c, 0.0), sd) + slope * (base + 3.0)
            for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                if drop and c in drop and i < drop[c] and arm == "swapped":
                    continue
                rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": mass})
    return items, rows


def run(*a, b=300, **k):
    return A.analyse_model(*a, b=b, t1_reading=A.POS, **CUES, **k)


def test_null_reads_no_positive_and_no_negative():
    r = run(*synth({}, seed=1))
    assert r["eligible"] == {"T2": True, "T3": True}
    for t in ("T2", "T3", "DN0"):
        assert r["tests"][t]["label"] in (A.ZERO, A.ND)


def test_planted_effects_read_positive():
    r = run(*synth({"mfail": 0.5, "u": 1.0, "n0": 0.3}, seed=2))
    assert [r["tests"][t]["label"] for t in ("T2", "T3", "DN0", "T3a")] == [A.POS] * 4
    assert r["account_reading"].startswith("consistent")
    assert r["tests"]["T2"]["nats"] == pytest.approx(1.0, abs=0.15)
    assert r["tests"]["T1"]["label"] == A.POS and r["tests"]["T1"]["label_source"] == "v1 frozen reading"


def test_planted_reversal_reads_negative_and_against():
    r = run(*synth({"u": -1.0, "n0": 0.3}, seed=3))
    assert r["tests"]["T2"]["label"] == A.NEG and r["tests"]["T3"]["label"] == A.NEG
    assert r["account_reading"].startswith("against the account")


def test_negative_n0_shift_is_not_consistent():
    r = run(*synth({"u": 0.0, "n0": -0.6}, seed=11))
    assert r["tests"]["DN0"]["label"] == A.NEG
    assert r["tests"]["T3"]["label"] == A.POS
    assert r["account_reading"].startswith("against the account (unpredicted negative shift")


def test_baseline_artefact_is_flagged():
    """delta grows with the neutral log-odds and nothing else: T3 is positive, T3a is not, and the reading says so."""
    r = run(*synth({}, seed=12, slope=0.8, n=600))
    assert r["tests"]["T3"]["label"] == A.POS
    assert r["tests"]["T3a"]["label"] != A.POS
    assert "baseline" in r["account_reading"] or not r["account_reading"].startswith("consistent")


def test_unmatched_u_excluded_from_t3_only():
    items, rows = synth({"u": 0.5, "n0": 0.5}, seed=13, unmatched=100)
    # make the unmatched U items carry a large shift: T3 must not see it, T2 must
    for r in rows:
        if r["transition_id"].startswith("u") and int(r["transition_id"][1:]) < 100 and r["condition"] == "yn_aligned":
            r["L"] += 5.0
    res = run(items, rows)
    assert abs(res["tests"]["T3"]["nats"]) < 0.3
    assert res["tests"]["T2"]["nats"] > 1.5


def test_tight_null_reads_about_zero():
    r = run(*synth({}, n=2500, sd=1.0, seed=4))
    assert r["tests"]["T2"]["label"] == A.ZERO
    assert r["tests"]["T3"]["label"] == A.ZERO


def test_gates():
    r = run(*synth({"u": 1.0}, seed=5, neutral=dict(NEUTRAL, i1=-3.0)), b=200)
    assert not r["gates"]["G_gap"] and r["tests"]["T2"]["label"].startswith("gate failed")
    r = run(*synth({"u": 1.0}, seed=6, neutral=dict(NEUTRAL, u=-3.0)), b=200)
    assert r["gates"]["G_gap"] and not r["gates"]["G_unc"]
    assert r["tests"]["T2"]["label"] == A.POS and r["tests"]["T3"]["label"].startswith("gate failed")
    r = run(*synth({}, seed=7, mass=0.3), b=100)
    assert not r["gates"]["G_valid"] and not r["eligible"]["T2"]
    r = run(*synth({}, seed=7, drop={"u": 30}), b=100)
    assert not r["gates"]["G_complete"] and r["complete_items"]["u"] == (270, 300)
    # the cue floor raises the competence threshold
    r = A.analyse_model(*synth({}, seed=8), b=100, cue_auc_i1_i0=0.99, cue_auc_u_n0=0.5)
    assert r["gate_thresholds"]["G_gap_auc_min"] == pytest.approx(1.04) and not r["gates"]["G_gap"]
    r = A.analyse_model(*synth({}, seed=8), b=100, cue_auc_i1_i0=0.6, cue_auc_u_n0=0.9)
    assert not r["gates"]["G_balance"] and not r["eligible"]["T3"] and r["eligible"]["T2"]
    # a planted goal effect never changes a gate
    g0 = run(*synth({}, seed=9), b=100)["gates"]
    g1 = run(*synth({"u": 3.0, "n0": 3.0, "i0": 3.0, "i1": -3.0}, seed=9), b=100)["gates"]
    assert g0 == g1


def test_scale_free():
    items, rows = synth({"mfail": 0.3, "u": 0.6, "n0": 0.2}, seed=10)
    a = run(items, rows, b=100)
    b = run(items, [dict(r, L=5 * r["L"]) for r in rows], b=100)
    for t in ("T1", "T2", "T3", "DN0", "T3a"):
        assert a["tests"][t]["estimate"] == pytest.approx(b["tests"][t]["estimate"])


def test_holm_and_outcome_table_are_exhaustive():
    assert A.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    labs = (A.POS, A.ZERO, A.NEG, A.ND)
    for t1, t2, t3, dn0, t3a in itertools.product(labs, repeat=5):
        s = A.account_reading(t1, t2, t3, dn0, t3a)
        assert s
        if A.NEG in (t2, t3, dn0):
            assert s.startswith("against the account")
        if s.startswith("consistent"):
            assert t2 == A.POS and t3 == A.POS and t3a == A.POS


def test_summary_intersection_union():
    mk = lambda lab: {"eligible": {"T2": True, "T3": True},  # noqa: E731
                      "tests": {t: {"label": lab} for t in ("T2", "T3")}}
    assert A.summary({"a": mk(A.POS), "b": mk(A.POS)})["T2"] == "positive in every eligible model"
    assert A.summary({"a": mk(A.POS), "b": mk(A.ND)})["T2"] == "mixed or not determined"
    assert A.summary({"a": mk(A.NEG)})["T3"].startswith("negative")


def test_auc_matches_brute_force():
    rng = np.random.default_rng(10)
    pos, neg = rng.normal(1, 1, 50).round(1), rng.normal(0, 1, 40).round(1)
    wp, wn = rng.integers(0, 3, 50).astype(float), rng.integers(0, 3, 40).astype(float)
    gt = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    brute = float((wp[:, None] * wn[None, :] * gt).sum() / (wp.sum() * wn.sum()))
    assert A._auc(pos, neg, wp, wn) == pytest.approx(brute)
