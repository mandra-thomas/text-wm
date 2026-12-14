"""X3 v2 (τ) analysis: planted-effect recovery, gates blind to the goal shift, scale invariance, the baseline-adjusted
interaction, the outcome table, and the power simulation's fast readings. Synthetic scores only."""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import numpy as np
import pytest

from wf.research.x3v2 import analysis as A
from wf.research.x3v2 import power as PW

B = 300
CUES = PW.CUES_OK


def planted(mu_u, mu_s, mu_um=None, n=600, seed=0, sd=1.0, scale=1.0, neutral=None):
    rng = np.random.default_rng(seed)
    g = PW.users_of(n)
    u = mu_u + sd * rng.normal(size=n)
    s = mu_s + rng.normal(size=n)
    items, rows = PW.synthetic_items(u, s, g, seed)
    if mu_um is not None:
        um = mu_um + sd * rng.normal(size=n)
        rows = [r for r in rows if not r["transition_id"].startswith("um")]
        for i in range(n):
            for arm, L in (("aligned", um[i] / 2), ("swapped", -um[i] / 2), ("absent", 0.0)):
                rows.append({"transition_id": f"um{i}", "condition": "yn_" + arm, "L": float(L), "first_mass": 0.9})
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
    res = A.analyse_model(*planted(0.8, 0.1, mu_um=0.8), CUES, b=B)
    lab = labels(res)
    assert lab["T2"] == lab["T3"] == lab["T3m"] == lab["T3a"] == A.POS
    assert res["tests"]["T2"]["status"] == "confirmatory" and res["tests"]["T3"]["status"] == "exploratory"
    assert res["account_reading"].startswith("consistent")
    assert res["tests"]["T2"]["estimate"] == pytest.approx(0.8, abs=0.12)


def test_planted_reversal_reads_negative():
    res = A.analyse_model(*planted(-0.5, 0.3), CUES, b=B)
    assert labels(res)["T2"] == A.NEG and labels(res)["T3"] == A.NEG
    assert res["account_reading"].startswith("against")


def test_uniform_shift_reads_no_interaction():
    res = A.analyse_model(*planted(0.4, 0.4, mu_um=0.4), CUES, b=B)
    assert labels(res)["T2"] == A.POS and labels(res)["T3"] != A.POS


def test_mention_control_separates_mention_level():
    """A shift that follows how often the products are named (um like s, u larger) reads T3 positive, T3m not."""
    res = A.analyse_model(*planted(0.8, 0.1, mu_um=0.1), CUES, b=B)
    assert labels(res)["T3"] == A.POS and labels(res)["T3m"] != A.POS
    assert "mentioned" in res["account_reading"]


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


def test_baseline_artefact_is_caught_by_t3a():
    """delta proportional to the neutral log-odds, with u above s on average: T3 positive from baseline alone, T3a
    not positive."""
    items, rows = planted(0.0, 0.0, neutral={"u": 2.0, "um": 2.0, "s1": 3.0, "s0": -3.0}, seed=3)
    by = {}
    for r in rows:
        by.setdefault(r["transition_id"], {})[r["condition"]] = r
    rng = np.random.default_rng(9)
    for tid, d in by.items():
        ln = d["yn_absent"]["L"]
        delta = 0.5 * ln + rng.normal()
        d["yn_aligned"]["L"], d["yn_swapped"]["L"] = ln + delta / 2, ln - delta / 2
    res = A.analyse_model(items, rows, CUES, b=B)
    assert labels(res)["T3"] == A.POS and labels(res)["T3a"] != A.POS
    assert res["account_reading"].startswith("larger shift on uncertain items, not separable from baseline")


def test_competence_and_balance_gates_need_their_cue_inputs():
    items, rows = planted(0.5, 0.0)
    res = A.analyse_model(items, rows, {}, b=B)
    assert not res["gates"]["G_comp"] and not res["gates"]["G_balance"] and not res["gates"]["G_balance_m"]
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


def test_outcome_table_is_exhaustive_and_ordered():
    labs = [A.POS, A.ZERO, A.NEG, A.ND, "gate failed: descriptive only"]
    seen = set()
    for t1, t2, t3, t3a, t3m, ds in itertools.product(labs + ["not read by v1"], labs, labs, labs, labs, labs):
        r = A.account_reading(t1, t2, t3, t3a, t3m, ds)
        assert isinstance(r, str) and r
        seen.add(r.split(";")[0].split(":")[0])
        if A.NEG in (t2, t3, t3m):
            assert r.startswith("against the account (reversal")
        elif A.NEG in (t1, ds):
            assert r.startswith("against the account (negative shift on settled")
        if r.startswith("consistent"):
            assert (t2, t3, t3a, t3m) == (A.POS,) * 4 and A.NEG not in (t1, ds)
    assert A.account_reading(A.ND, A.POS, A.POS, A.POS, A.POS, A.ZERO).endswith("settled items protected")


def test_summary_intersection_union():
    mk = lambda lab, el=True: {"tests": {"T2": {"label": lab}, "T3": {"label": lab}, "T3m": {"label": lab}},  # noqa: E731
                               "eligible": {"T2": el, "T3": el, "T3m": el}}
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
