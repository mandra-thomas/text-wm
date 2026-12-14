"""Planted-effect tests for wf.research.x34v2.analysis (synthetic scores only; no model). About 10 s."""
import itertools

import numpy as np
import pytest

from wf.research.x34v2 import analysis as A

NEUTRAL = {"twin": 3.0, "mfail": -3.0, "i1": 3.0, "i0": -3.0, "u": -1.5, "n0": -3.0}


def synth(delta: dict, n: int = 300, sd: float = 1.0, seed: int = 0, neutral=None, mass: float = 0.9):
    """n worlds per class family; v1 classes on their own worlds, tail-gap classes share worlds."""
    rng = np.random.default_rng(seed)
    neutral = neutral or NEUTRAL
    items, rows = [], []
    for c in neutral:
        for i in range(n):
            w = f"v1/{i}" if c in ("twin", "mfail") else f"v2/{i}"
            tid = f"{c}{i}"
            items.append({"id": tid, "item_set": c, "game_id": w, "reference_p": 0.08 if c == "u" else float(c in ("i1", "twin"))})
            d = rng.normal(delta.get(c, 0.0), sd)
            base = neutral[c] + rng.normal(0, 0.5)
            for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": mass})
    return items, rows


PASS = {"yn": {"pass": True}}


def test_null_reads_no_positive_and_no_negative():
    items, rows = synth({}, seed=1)
    r = A.analyse_model(items, rows, b=300, comp_t1=PASS)
    assert all(r["eligible"].values())
    for t in ("T1", "T2", "T3"):
        assert r["tests"][t]["label"] in (A.ZERO, A.ND)


def test_planted_effects_read_positive():
    items, rows = synth({"mfail": 0.5, "u": 1.0, "n0": 0.3}, seed=2)
    r = A.analyse_model(items, rows, b=300, comp_t1=PASS)
    assert [r["tests"][t]["label"] for t in ("T1", "T2", "T3")] == [A.POS] * 3
    assert r["account_reading"].startswith("consistent: goal acts as a hint")
    assert r["tests"]["T2"]["nats"] == pytest.approx(1.0, abs=0.15)


def test_planted_reversal_reads_negative_and_against():
    items, rows = synth({"mfail": 0.5, "u": -1.0, "n0": 0.3}, seed=3)
    r = A.analyse_model(items, rows, b=300, comp_t1=PASS)
    assert r["tests"]["T2"]["label"] == A.NEG
    assert r["tests"]["T3"]["label"] == A.NEG
    assert r["account_reading"].startswith("against the account")


def test_tight_null_reads_about_zero():
    items, rows = synth({}, n=2500, sd=1.0, seed=4)
    r = A.analyse_model(items, rows, b=300, comp_t1=PASS)
    assert r["tests"]["T2"]["label"] == A.ZERO
    assert r["tests"]["T3"]["label"] == A.ZERO


def test_gates_block_tests_and_use_neutral_only():
    flat = dict(NEUTRAL, i1=-3.0)  # I1 not separated from I0 under the neutral line
    items, rows = synth({"u": 1.0}, seed=5, neutral=flat)
    r = A.analyse_model(items, rows, b=200, comp_t1=PASS)
    assert not r["gates"]["G_gap"]
    assert r["tests"]["T2"]["label"].startswith("gate failed")
    same = dict(NEUTRAL, u=-3.0)  # U not treated as less settled than N0
    items, rows = synth({"u": 1.0}, seed=6, neutral=same)
    r = A.analyse_model(items, rows, b=200, comp_t1=PASS)
    assert r["gates"]["G_gap"] and not r["gates"]["G_unc"]
    assert r["tests"]["T2"]["label"] == A.POS
    assert r["tests"]["T3"]["label"].startswith("gate failed")
    items, rows = synth({}, seed=7, mass=0.3)
    r = A.analyse_model(items, rows, b=100, comp_t1=PASS)
    assert not r["gates"]["G_valid_tail_gap"] and not r["eligible"]["T2"]
    # a planted goal effect never changes a gate: gates read the neutral arm only
    g0 = A.analyse_model(*synth({}, seed=8), b=100, comp_t1=PASS)["gates"]
    g1 = A.analyse_model(*synth({"u": 3.0, "n0": 3.0, "i0": 3.0, "i1": -3.0}, seed=8), b=100, comp_t1=PASS)["gates"]
    assert g0 == g1


def test_t3_is_scale_free():
    """Multiplying every score by 5 (a model with a five-fold larger spread) leaves T1-T3 unchanged."""
    items, rows = synth({"mfail": 0.3, "u": 0.6, "n0": 0.2}, seed=9)
    big = [dict(r, L=5 * r["L"]) for r in rows]
    a = A.analyse_model(items, rows, b=100, comp_t1=PASS)
    b = A.analyse_model(items, big, b=100, comp_t1=PASS)
    for t in ("T1", "T2", "T3"):
        assert a["tests"][t]["estimate"] == pytest.approx(b["tests"][t]["estimate"])


def test_holm_and_outcome_table_are_exhaustive():
    assert A.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    labs = (A.POS, A.ZERO, A.NEG, A.ND)
    for t1, t2, t3 in itertools.product(labs, repeat=3):
        s = A.account_reading(t1, t2, t3)
        assert s
        if A.NEG in (t2, t3):
            assert s.startswith("against the account")


def test_summary_intersection_union():
    mk = lambda lab: {"eligible": {"T1": True, "T2": True, "T3": True},  # noqa: E731
                      "tests": {t: {"label": lab} for t in ("T1", "T2", "T3")}}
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
