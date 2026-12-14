"""X3 v2 (τ) analysis: planted-effect recovery, gates blind to the goal shift, scale invariance, the baseline-adjusted
interaction, the outcome table, and the power simulation's fast readings. Synthetic scores only."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from wf.research.x3v2 import analysis as A
from wf.research.x3v2 import power as PW

B = 300
CUES = PW.CUES_OK


def _reshift(rows, cls_prefix, d):
    """Give the items of one class (ids cls_prefix + index) new goal shifts d, keeping their neutral log-odds."""
    by = {}
    for r in rows:
        by.setdefault(r["transition_id"], {})[r["condition"]] = r
    for i, x in enumerate(d):
        arms = by[f"{cls_prefix}{i}"]
        ln = arms["yn_absent"]["L"]
        arms["yn_aligned"]["L"], arms["yn_swapped"]["L"] = ln + x / 2, ln - x / 2


def planted(mu_u, mu_s, mu_um=None, mu_uv=None, n=600, seed=0, sd=1.0, scale=1.0, neutral=None):
    rng = np.random.default_rng(seed)
    g = PW.users_of(n)
    u = mu_u + sd * rng.normal(size=n)
    s = mu_s + rng.normal(size=n)
    items, rows = PW.synthetic_items(u, s, g, seed)
    for pre, mu in (("um", mu_um), ("uv", mu_uv)):
        if mu is not None:
            _reshift(rows, pre, mu + sd * rng.normal(size=n))
    if neutral is not None:  # move every line of an item by the same amount so its neutral log-odds is neutral[class]
        lab = {t["id"]: t for t in items}
        base = {r["transition_id"]: r["L"] for r in rows if r["condition"] == "yn_absent"}
        for r in rows:
            t = lab[r["transition_id"]]
            key = t.get("settled_outcome") or t["item_set"]
            if key in neutral:
                r["L"] += neutral[key] - base[r["transition_id"]]
    for r in rows:
        r["L"] *= scale
    return items, rows


def labels(res):
    return {t: res["tests"][t]["label"] for t in A.LABELLED}


def test_null_reads_no_positive():
    res = A.analyse_model(*planted(0.0, 0.0), CUES, b=B)
    assert all(v != A.POS for v in labels(res).values())
    assert all(res["gates"].values())


def test_planted_account_is_recovered():
    res = A.analyse_model(*planted(0.9, 0.3), CUES, b=B)
    lab = labels(res)
    for t in ("T2", "T3", "T3a", "T3m", "T3ma", "T3v", "T3va", "T3s0", "DS"):
        assert lab[t] == A.POS, t
    assert res["tests"]["T2"]["status"] == "confirmatory" and res["tests"]["T3"]["status"] == "exploratory"
    assert res["account_reading"].startswith("consistent")
    assert res["tests"]["T2"]["estimate"] == pytest.approx(0.9, abs=0.12)
    assert res["account_reading"].endswith("settled items also shifted")


def test_planted_reversal_reads_negative():
    res = A.analyse_model(*planted(-0.5, 0.3), CUES, b=B)
    assert labels(res)["T2"] == A.NEG and labels(res)["T3"] == A.NEG
    assert res["account_reading"].startswith("against")


def test_uniform_shift_reads_no_interaction():
    res = A.analyse_model(*planted(0.4, 0.4), CUES, b=B)
    assert labels(res)["T2"] == A.POS and labels(res)["T3"] != A.POS


def test_mention_control_separates_mention_level():
    """A shift that follows how often the products are named (um like s, u larger) reads T3 positive, T3m not."""
    res = A.analyse_model(*planted(0.8, 0.1, mu_um=0.1), CUES, b=B)
    assert labels(res)["T3"] == A.POS and labels(res)["T3m"] != A.POS
    assert "mentioned" in res["account_reading"]


def test_identity_control_separates_the_product_identity_inference():
    """A shift that disappears once the history shows the new item's product (uv like s) reads T3 positive, T3v not."""
    res = A.analyse_model(*planted(0.8, 0.1, mu_uv=0.1), CUES, b=B)
    assert labels(res)["T3"] == A.POS and labels(res)["T3v"] != A.POS
    assert "belongs to the product" in res["account_reading"]


def test_gates_do_not_read_the_goal_shift():
    ref = A.analyse_model(*planted(0.0, 0.0), CUES, b=B)
    for mu_u, mu_s in ((1.0, 0.0), (-1.0, 0.5), (2.0, 2.0)):
        res = A.analyse_model(*planted(mu_u, mu_s), CUES, b=B)
        assert res["gates"] == ref["gates"]
        assert res["descriptive"]["G_comp_auc"]["estimate"] == ref["descriptive"]["G_comp_auc"]["estimate"]


def test_scale_invariance():
    a = A.analyse_model(*planted(0.5, 0.1), CUES, b=B)
    b = A.analyse_model(*planted(0.5, 0.1, scale=5.0), CUES, b=B)
    assert labels(a) == labels(b) and a["gates"] == b["gates"]
    assert a["tests"]["T2"]["estimate"] == pytest.approx(b["tests"]["T2"]["estimate"])


def _artefact(fn, seed=3):
    """No true goal effect: every item's shift is fn(neutral log-odds) plus noise; u, um, uv sit between s0 and s1."""
    items, rows = planted(0.0, 0.0, seed=seed)
    by = {}
    for r in rows:
        by.setdefault(r["transition_id"], {})[r["condition"]] = r
    rng = np.random.default_rng(seed + 1)
    for d in by.values():
        ln = d["yn_absent"]["L"]
        delta = fn(ln) + 0.5 * rng.normal()
        d["yn_aligned"]["L"], d["yn_swapped"]["L"] = ln + delta / 2, ln - delta / 2
    return A.analyse_model(items, rows, CUES, b=B)


def test_confidence_artefact_is_caught_by_t3a():
    """Review R3: a shift that grows as the neutral log-odds approach 0 (u between s0 and s1) makes T3 positive with
    no goal effect; the |L| term keeps T3a from reading positive."""
    res = _artefact(lambda L: 0.3 * (3 - abs(L)))
    assert labels(res)["T3"] == A.POS and labels(res)["T3a"] != A.POS
    assert res["account_reading"].startswith("larger shift on uncertain items, not separable from baseline")
    assert res["abs_logodds_overlap"]["T3"] >= A.OVERLAP_MIN


def test_negative_interaction_from_baseline_is_not_a_reversal():
    """A shift that shrinks near 0 log-odds makes T3 negative with no goal effect; T3a is not negative, so the table
    does not read a reversal."""
    res = _artefact(lambda L: 0.3 * abs(L))
    assert labels(res)["T3"] == A.NEG and labels(res)["T3a"] != A.NEG
    assert not res["account_reading"].startswith("against")


def test_no_overlap_makes_t3a_not_determined():
    items, rows = planted(0.8, 0.1, neutral={"u": 0.0, "um": 0.0, "uv": 0.0, "s1": 4.0, "s0": -4.0})
    res = A.analyse_model(items, rows, CUES, b=B)
    assert res["abs_logodds_overlap"]["T3"] < A.OVERLAP_MIN and labels(res)["T3a"] == A.ND


def test_competence_and_balance_gates_need_their_cue_inputs():
    items, rows = planted(0.5, 0.0)
    res = A.analyse_model(items, rows, {}, b=B)
    assert not res["gates"]["G_comp"] and not res["gates"]["G_length"] and not res["gates"]["G_length_m"]
    assert res["tests"]["T2"]["label"] == "gate failed: descriptive only"
    hi = A.analyse_model(items, rows, {**CUES, "G_comp_cue_auc": 0.99}, b=B)
    assert not hi["gates"]["G_comp"]  # the floor is the cue AUC plus 0.05, capped by nothing
    bal = A.analyse_model(items, rows, {**CUES, "G_balance_u_vs_s": 0.8}, b=B)
    assert not bal["eligible"]["T3"] and bal["eligible"]["T2"]


def test_uncertainty_gate_reads_the_neutral_line_only():
    items, rows = planted(0.5, 0.0, neutral={"u": 4.0, "um": 4.0})  # u above s1: not treated as uncertain
    res = A.analyse_model(items, rows, CUES, b=B)
    assert not res["gates"]["G_unc"] and res["eligible"]["T2"] and not res["eligible"]["T3"]


def test_incomplete_scoring_fails_completeness():
    items, rows = planted(0.5, 0.0)
    drop = {f"u{i}" for i in range(40)}
    rows = [r for r in rows if not (r["transition_id"] in drop and r["condition"] == "yn_swapped")]
    res = A.analyse_model(items, rows, CUES, b=B)
    assert not res["gates"]["G_complete"]


def test_validity_gate_uses_the_mass():
    items, rows = planted(0.5, 0.0)
    for r in rows:
        r["first_mass"] = 0.3
    assert not A.analyse_model(items, rows, CUES, b=B)["gates"]["G_valid"]


def test_outcome_table_rows():
    import random

    labs = [A.POS, A.ZERO, A.NEG, A.ND, "gate failed: descriptive only"]
    keys = ("T1", "T2", "T3", "T3a", "T3m", "T3ma", "T3v", "T3va", "DS")
    rng = random.Random(0)
    for _ in range(30000):
        lab = {k: rng.choice(labs + (["not read by v1"] if k == "T1" else [])) for k in keys}
        r = A.account_reading(lab)
        assert isinstance(r, str) and r
        if lab["T2"] == A.NEG:
            assert r == "against the account (reversal on uncertain items)"
        elif any(lab[t] == A.NEG and lab[t + "a"] == A.NEG for t in ("T3", "T3m", "T3v")):
            assert r.startswith("against the account (reversal of the interaction")
        elif A.NEG in (lab["T1"], lab["DS"]):
            assert r.startswith("against the account (negative shift on settled")
        if r.startswith("consistent"):
            assert all(lab[t] == A.POS for t in ("T2", "T3", "T3a", "T3m", "T3ma", "T3v", "T3va"))
    full = {k: A.POS for k in keys} | {"T1": A.ND, "DS": A.ZERO}
    assert A.account_reading(full).endswith("settled items protected")
    assert A.account_reading({k: A.POS for k in keys} | {"T3va": A.ND}).startswith("larger shift on uncertain items; the identity")
    assert A.account_reading({"T2": A.POS, "T3": A.NEG, "T3a": A.ND}).startswith("an interaction reads negative")


def test_summary_intersection_union():
    mk = lambda lab, el=True: {"tests": {t: {"label": lab} for t in ("T2", "T3", "T3m", "T3v")},  # noqa: E731
                               "eligible": {t: el for t in ("T2", "T3", "T3m", "T3v")}}
    assert A.summary({"a": mk(A.POS), "b": mk(A.POS)})["T2"] == "positive in every eligible model"
    assert A.summary({"a": mk(A.POS), "b": mk(A.NEG, False)})["T2"] == "positive in every eligible model"
    assert A.summary({"a": mk(A.POS), "b": mk(A.NEG)})["T2"].startswith("negative")


def test_power_fast_labels_agree_with_the_bootstrap():
    agree = PW.bootstrap_check(600, PW.SCENARIOS["account, medium"], reps=3, b=200)
    assert agree["T2"] >= 2 / 3 and agree["T3"] >= 2 / 3


def test_power_null_and_large():
    null = PW.simulate(600, PW.SCENARIOS["null"], 1.0, 0.5, 0.2, reps=200, seed=1)
    assert null["T2"].get("positive", 0) <= 0.02 and null["T3"].get("positive", 0) <= 0.02
    big = PW.simulate(600, PW.SCENARIOS["account, large"], 1.0, 0.5, 0.2, reps=100, seed=2)
    assert big["T2"]["positive"] == 1.0 and big["T3"]["positive"] >= 0.95


# ---------------- the predictions' commitment ----------------

DESIGN = Path(__file__).resolve().parents[2] / "notes" / "research" / "X3v2_tau_design.md"
START, END = "### 2.2 Label probabilities", "**Commitment.**"


def predictions_sha(text: str) -> str:
    lines = text.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith(START))
    j = next(k for k, ln in enumerate(lines) if k > i and ln.startswith(END))
    return hashlib.sha256("\n".join(lines[i:j]).rstrip("\n").encode()).hexdigest()


def test_predictions_section_matches_its_recorded_sha():
    text = DESIGN.read_text()
    import re

    recorded = re.search(r"PREDICTIONS_SHA256 = `([0-9a-f]{64})`", text).group(1)
    assert predictions_sha(text) == recorded


def test_score_loading_is_strict(tmp_path):
    import json

    hashes = {"a": "h1"}
    p = tmp_path / "scores.jsonl"
    p.write_text(json.dumps({"transition_id": "a", "condition": "yn_absent", "item_hash": "h1", "L": 0.0}) + "\n")
    assert len(A.load_scores(str(p), hashes, "sha", "qwen3-8b")) == 1
    p.write_text(json.dumps({"transition_id": "a", "condition": "yn_absent", "L": 0.0}) + "\n")
    with pytest.raises(SystemExit):
        A.load_scores(str(p), hashes, "sha", "qwen3-8b")
    row = json.dumps({"transition_id": "a", "condition": "yn_absent", "item_hash": "h1", "L": 0.0})
    p.write_text(row + "\n" + row + "\n")
    with pytest.raises(SystemExit):
        A.load_scores(str(p), hashes, "sha", "qwen3-8b")
    p.write_text(row + "\n")
    (tmp_path / "done.json").write_text(json.dumps({"items_sha256": "other", "model": "qwen3-8b"}))
    with pytest.raises(SystemExit):
        A.load_scores(str(p), hashes, "sha", "qwen3-8b")
