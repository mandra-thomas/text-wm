"""W3 tests (notes/research/W3_oracle_info_design.md): state reconstruction, prompts and blocks, leakage, the analysis
on planted effects (every reading branch), the gate, and the scorer's resume path in mock mode.

The fixture tests/data/w3_x2_pairs_sample.jsonl holds six real X2 TextWorld pairs (twin and mention-matched failure).
Set W3_X2_ITEMS to the full X2 TextWorld items file to run the whole-file checks as well.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from wf.research.w3 import analysis as A
from wf.research.w3 import prompts as P
from wf.research.w3 import state as S
from wf.research.x2 import prompts as X2P

FIX = Path(__file__).parent / "data" / "w3_x2_pairs_sample.jsonl"


def _items(full: bool = False) -> list[dict]:
    p = os.environ.get("W3_X2_ITEMS") if full else None
    src = Path(p) if p else FIX
    return [json.loads(x) for x in src.read_text().splitlines() if x.strip()]


@pytest.fixture(params=[False, True], ids=["fixture", "full"])
def items(request):
    if request.param and not os.environ.get("W3_X2_ITEMS"):
        pytest.skip("W3_X2_ITEMS not set")
    return P.scored(_items(request.param))


# ---------------- state ----------------

def test_observed_and_true_state_agree(items):
    for t in items:
        assert S.consistency(P.item_spec(t), t["history_text"]) == [], t["id"]
        assert [(a, o) for a, o in t["history_pairs"]] == [(a, "\n".join(r)) for a, r in S.turns(t["history_text"])]
    for ex in X2P.fewshot():
        assert S.consistency(P.example_spec(ex), ex["history"]) == []


def test_twin_and_failure_differ_only_in_the_location_condition(items):
    for f, t in P.pairs(items):
        cf = P.conditions(S.observed(f["history_text"]), P.item_spec(f), f["action"])
        ct = P.conditions(S.observed(t["history_text"]), P.item_spec(t), t["action"])
        assert dict((k, v) for k, _, v in cf) == {"loc": False, "open": True, "in": True}
        assert dict((k, v) for k, _, v in ct) == {"loc": True, "open": True, "in": True}


# ---------------- prompts ----------------

def test_L0_is_x2_byte_for_byte(items):
    for t in items:
        for ln in P.LINES:
            assert P.messages(t, "L0", ln, "pred") == X2P.arm_messages(t, "yn_" + ln)


def test_probe_wording_is_f3_positive_location_probe(items):
    for t in items:
        h = t["action"].split(" from ")[1]
        assert P.probe_question(t["action"]) == (f"Question: before this action, is the agent in the same room as the "
                                                 f"{h}? Answer Yes or No.\nAnswer:")
        q = P.messages(t, "L0", "absent", "probe")[-1]["content"]
        x2q = X2P.arm_messages(t, "yn_absent")[-1]["content"]
        assert q[: -len(P.probe_question(t["action"]))] == x2q[: -len(X2P.yn_question(t["candidates"]["o_minus"]))]


def _blk(t, c):
    return P.block(c, P.item_spec(t), t["history_text"], t["action"])


def test_blocks_do_not_depend_on_the_task_line(items):
    for t in items:
        for c in P.CONDS[1:]:
            bodies = {ln: P.messages(t, c, ln, "pred")[-1]["content"] for ln in P.LINES}
            blk = _blk(t, c)
            assert all(blk in b for b in bodies.values())
            assert t["task_line"] not in blk and t["swapped_task_line"] not in blk


def test_control_prompts_differ_from_their_treatment_in_one_query_line(items):
    """The whole message list, examples included (review W3 method, finding 1)."""
    for t in items:
        for ct, tr in P.TREATMENT.items():
            for r in ("pred", "probe", "placebo"):
                x, y = P.messages(t, tr, "aligned", r), P.messages(t, ct, "aligned", r)
                assert x[:-1] == y[:-1], (t["id"], ct)
                a, b = x[-1]["content"].splitlines(), y[-1]["content"].splitlines()
                diff = [(i, j) for i, j in zip(a, b) if i != j]
                assert len(a) == len(b) and len(diff) == 1, (t["id"], ct)
                assert diff[0][1].endswith(P.MASK) if ct != "Fi" else diff[0][1].endswith("is the receptacle in this action: no")


def test_controls_do_not_tell_the_twin_from_its_failure(items):
    for f, t in P.pairs(items):
        for c in ("Km", "Qm", "Fm", "Fi"):
            assert _blk(f, c) == _blk(t, c), (t["id"], c)


def test_irrelevant_receptacle_is_another_one_and_true(items):
    for t in items:
        g = P.irrelevant_receptacle(t["history_text"], t["action"])
        assert g != S.parse_action(t["action"])[2] and g in t["history_text"]


def test_placebo_word_never_appears(items):
    for t in items:
        for c in P.CONDS:
            for ln in P.LINES:
                assert "window" not in " ".join(m["content"] for m in P.messages(t, c, ln, "pred")).lower()


def test_known_state_blocks_mention_only_what_the_history_mentions(items):
    for t in items:
        body = "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))
        y = t["swapped_goal_object"]
        for c in ("K", "Km", "Q", "Qm", "F", "Fm", "Fi", "FR", "Fonly"):
            named = bool(re.search(rf"\b{y}\b", _blk(t, c)))
            assert (not named) or re.search(rf"\b{y}\b", body), (t["id"], c)


def test_fonly_has_no_history_and_keeps_the_line(items):
    t = items[0]
    for ln in P.LINES:
        q = P.messages(t, "Fonly", ln, "pred")[-1]["content"]
        assert "History:" not in q and "> " not in q
        line = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": X2P.NEUTRAL_LINE}[ln]
        assert line in q


def test_examples_carry_the_same_block_kind(items):
    t = items[0]
    for c in P.CONDS[1:]:
        m = P.messages(t, c, "aligned", "pred")
        users = [x["content"] for x in m if x["role"] == "user"]
        head = P.HEADER["K" if c in ("K", "Km") else "Q" if c in ("Q", "Qm") else "F"]
        assert all(head in u for u in users)


def test_units_and_design_counts(items):
    f, t = P.pairs(items)[0]
    for m in P.MODELS:
        for x in (f, t):
            assert len(set(P.units(x, m, smoke=True))) == len(P.units(x, m, smoke=True))
    assert len(P.units(f, "qwen3-8b")) == 9 * 3 + 5 + 8 and len(P.units(t, "qwen3-8b")) == 9 + 5
    assert len(P.units(f, "llama3.1-8b")) == 5 * 3 + 5 and len(P.units(t, "llama3.1-8b")) == 5 + 5
    assert set(P.units(f, "llama3.1-8b")) < set(P.units(f, "qwen3-8b"))


# ---------------- analysis: planted effects ----------------
# Every condition gets its own effect, so a wrong denominator, sign, line or direction changes a point estimate.

EFFECT = {"L0": 4.0, "K": 1.0, "Km": 2.0, "Q": 0.9, "Qm": 3.0, "F": 1.2, "Fm": 2.4, "Fi": 3.6, "FR": 0.6, "Fonly": 0.3}
M1, M2 = P.PRIMARY_MODELS
SEC = P.SECONDARY_MODELS[0]


def _synth_items(n=200, n_worlds=100):
    out = []
    for i in range(n):
        for s_ in ("mfail", "twin"):
            out.append({"id": f"{s_}{i}", "pair_id": f"p{i:04d}", "item_set": s_, "game_id": f"w{i % n_worlds}",
                        "item_hash": f"h{s_}{i}", "action": "take x from h",
                        "history_text": "r\n> look\n" + ("the h" if s_ == "twin" else "nothing")})
    return out


def _synth(model=M1, effect=None, noise=0.1, seed=0, items=None, fail=0.0, twin=3.0, probe_L0=3.0, probe_F=3.0,
           goal_probe=0.0, placebo=0.0, mass=None, failF=None, twinFi=None, per_world=None):
    """One model's planted data. `fail`/`twin`: neutral log-odds; failF: failures' level at F, FR; twinFi: twins at Fi."""
    rng = np.random.default_rng(seed)
    items = items or _synth_items()
    eff = {**EFFECT, **(effect or {})}
    v, ms = {}, {}
    for t in items:
        i = t["id"]
        f = t["item_set"] == "mfail"
        for c in ("L0",) + P.pred_conds(model):
            lvl = (failF if failF is not None and c in ("F", "FR") else fail) if f else \
                (twinFi if twinFi is not None and c == "Fi" else twin)
            e = eff[c] if f else 0.0
            if per_world is not None and f:
                e += per_world[int(t["game_id"][1:])]
            z = rng.normal(0, noise)
            for ln, x in (("aligned", lvl + (e + z) / 2), ("swapped", lvl - (e + z) / 2), ("absent", lvl + rng.normal(0, 0.1) - (0.5 if f else 0))):
                v[(i, c, "pred", ln)] = x
        for c in P.PROBE_CONDS:
            lv = probe_F if c == "F" else probe_L0
            v[(i, c, "probe", "absent")] = (-lv if f else lv) + rng.normal(0, 0.3)
        if f and model in P.PRIMARY_MODELS:
            for c in P.GOAL_PROBE_CONDS:
                for r, g in (("probe", goal_probe), ("placebo", placebo)):
                    b = rng.normal(-4, 0.1) if g == 0 else rng.normal(0, 0.1)
                    v[(i, c, r, "aligned")], v[(i, c, r, "swapped")] = b + g / 2, b - g / 2
    for k in v:
        ms[k] = (mass or {}).get((k[1], k[2]), (mass or {}).get((k[1], k[2], k[3]), 0.99))
    return {"v": v, "mass": ms, "ntok": {}, "complete": True, "n_missing": 0, "missing_examples": [], "problems": [],
            "n_problems": 0}


PASS = {"pass": True}


def _run(data=None, b=120, gate=None, **kw):
    items = _synth_items()
    data = data or {M1: _synth(items=items, **kw)}
    return A.analyse(items, data, gate or {m: PASS for m in P.PRIMARY_MODELS}, b=b)


def _one(**kw):
    return _run(**kw)["per_model"][M1]


def test_point_estimates_of_every_estimand():
    q = {k: x["est"] for k, x in _one(noise=0.0)["quantities"].items()}
    want = {"E_L0": 4.0, "E_F": 1.2, "kappa_F": 0.5, "kappa_K": 0.5, "kappa_Q": 0.3, "kappa_Fi": 1 / 3, "beta_Fm": 0.6,
            "beta_Km": 0.5, "beta_Qm": 0.75, "beta_Fi": 0.9, "rho_FR": 0.5, "rho_Fonly": 0.25, "info_F": 1.2,
            "info_K": 1.0, "total_Q": 0.225, "total_L0": 1.0}
    for k, x in want.items():
        assert abs(q[k] - x) < 1e-9, (k, q[k], x)
    sig = lambda x: 1 / (1 + np.exp(-x))
    ps = lambda e: sig(e / 2) - sig(-e / 2)
    assert abs(q["PS_F"] - ps(1.2)) < 1e-9 and abs(q["kappap_F"] - ps(1.2) / ps(2.4)) < 1e-9
    assert abs(q["betap_Fm"] - ps(2.4) / ps(4.0)) < 1e-9
    assert q["to_success_F"] == 1.0 and q["to_failure_F"] == 0.0   # aligned above 0, swapped below: toward success
    r = {k: x["est"] for k, x in _one(noise=0.0, effect={"F": -1.2})["quantities"].items()}
    assert r["to_success_F"] == 0.0 and r["to_failure_F"] == 1.0 and r["E_F"] == pytest.approx(-1.2)


def test_auc_and_probe_directions_and_subset():
    q = {k: x["est"] for k, x in _one(twin=3.0, fail=-3.0)["quantities"].items()}
    assert q["A_F"] == 1.0 and q["Pr_L0"] == 1.0 and q["posF_F"] == 0.0 and q["posT_F"] == 1.0
    assert q["probe_acc_fail_L0"] == 1.0 and q["probe_acc_twin_F"] == 1.0
    q = {k: x["est"] for k, x in _one(twin=-3.0, fail=3.0, probe_L0=-3.0)["quantities"].items()}
    assert q["A_F"] == 0.0 and q["Pr_L0"] == 0.0 and q["probe_acc_fail_L0"] == 0.0
    items = _synth_items()
    d = _synth(items=items, noise=0.0)
    for k in range(200):   # 60 failures with a wrong raw-history location answer and no raw-history effect
        if k < 60:
            d["v"][(f"mfail{k}", "L0", "probe", "absent")] = 2.0
            d["v"][(f"mfail{k}", "L0", "pred", "aligned")] = d["v"][(f"mfail{k}", "L0", "pred", "swapped")]
    r = _run({M1: d})["per_model"][M1]
    assert r["n_known"] == 140
    assert r["quantities"]["E_L0_known"]["est"] == pytest.approx(4.0) and r["quantities"]["E_L0_unknown"]["est"] == 0.0


def test_goal_shift_on_other_questions():
    q = {k: x["est"] for k, x in _one(noise=0.0, goal_probe=0.6, placebo=-0.3)["quantities"].items()}
    assert q["GP_probe_F"] == pytest.approx(0.6) and q["GP_placebo_F"] == pytest.approx(-0.3)
    assert q["GPr_probe_F"] == pytest.approx(0.5) and q["GPr_probe_Fm"] == pytest.approx(0.25)


def test_bootstrap_clusters_on_worlds():
    """Effects that differ by world, not by item, must widen the interval about sqrt(items per world) times."""
    items = _synth_items(n=200, n_worlds=20)
    rng = np.random.default_rng(3)
    pw = rng.normal(0, 2, 20)
    d = _synth(items=items, noise=0.0, per_world=pw)
    iv = A.analyse(items, {M1: d}, {M1: PASS}, b=600)["per_model"][M1]["quantities"]["E_F"]["ci95"]
    se = (iv[1] - iv[0]) / 3.92
    assert 0.6 * pw.std() / np.sqrt(20) < se < 1.5 * pw.std() / np.sqrt(20)


def test_primary_level_is_fixed_and_used():
    """Six readings whatever completes; readings use the wider interval, not the 95% one."""
    assert A.PRIMARY_LEVEL == 1 - 0.05 / 6
    items = _synth_items()
    d = _synth(items=items, noise=4.0)
    r1 = A.analyse(items, {M1: d}, {M1: PASS, M2: PASS}, b=300)
    r2 = A.analyse(items, {M1: d, M2: dict(d, complete=False)}, {M1: PASS, M2: PASS}, b=300)
    assert r1["per_model"][M1]["quantities"]["kappa_F"] == r2["per_model"][M1]["quantities"]["kappa_F"]
    assert r2["completeness"][M2]["complete"] is False and M2 not in r2["per_model"]
    q = r1["per_model"][M1]["quantities"]
    assert q["kappa_F"]["ci_primary"][0] < q["kappa_F"]["ci95"][0] and q["kappa_F"]["ci_primary"][1] > q["kappa_F"]["ci95"][1]
    fake = {k: {"est": 0, "ci95": [0.5, 0.6], "ci_primary": [0.5, 0.9]} for k in ("kappa_F", "kappap_F")}
    fake.update({k: {"est": 1, "ci95": [1, 2], "ci_primary": [1, 2]} for k in ("E_Fm", "PS_Fm")})
    assert A.share_reading(fake, "kappa_F", "Fm", "ci95") == "partly kept"
    assert A.share_reading(fake, "kappa_F", "Fm", "ci_primary").startswith("not determined")
    # the reading in the output is the one made from ci_primary
    f = r1["per_model"][M1]
    assert f["readings_primary"]["kappa_F"] == A.share_reading(q, "kappa_F", "Fm", "ci_primary")
    assert f["readings_primary"]["PS_F"] == A.resid_reading(q["PS_F"]["ci_primary"])


@pytest.mark.parametrize("F,label", [(-2.4, "reversed"), (0.0, "removed"), (1.2, "partly kept"), (2.4, "kept"), (4.8, "larger")])
def test_planted_kappa_F_labels(F, label):
    r = _one(effect={"F": F})["readings_primary"]
    if label == "larger":   # 4.8 against 2.4: the probability ratio agrees (1.6)
        assert r["kappa_F"] == "larger"
    else:
        assert r["kappa_F"] == label
    assert r["kappa_K"] == "partly kept"   # its own control, not F's
    assert r["PS_F"] == {"reversed": "reversed", "removed": "negligible (within 0.02)"}.get(label, "present")


def test_planted_kappa_K_uses_its_own_control_and_gates():
    r = _one(effect={"K": 2.0, "Km": 2.0, "F": 0.0})["readings_primary"]
    assert r["kappa_K"] == "kept" and r["kappa_F"] == "removed"
    r = _one(effect={"Km": 0.0}, mass=None)["readings_primary"]
    assert r["kappa_K"].startswith("not read: no goal effect") and r["kappa_F"] == "partly kept"


def test_planted_undecided_and_scale_disagreement():
    assert _one(effect={"F": 1.8}, noise=8.0)["readings_primary"]["kappa_F"].startswith("not determined (nats: undecided")
    # saturated: the same nats effect with every answer pushed far below zero at F only (nats kept, probability gone)
    r = _one(effect={"F": 2.4}, failF=-12.0)["readings_primary"]
    assert r["kappa_F"] == "not determined (nats: kept; probability: removed)"


def test_planted_not_read_branches():
    assert _one(effect={"Fm": 0.0})["readings_primary"]["kappa_F"].startswith("not read: no goal effect")
    assert _one(probe_F=-3.0)["readings_primary"]["kappa_F"].startswith("not read: the stated value")
    for key in (("F", "pred"), ("Fm", "pred")):
        assert _one(mass={key: 0.2})["readings_primary"]["kappa_F"] == "not read: readout mass", key
    assert _one(mass={("F", "pred", "swapped"): 0.2})["readings_primary"]["kappa_F"] == "not read: readout mass"
    r = _one(mass={("F", "probe"): 0.2})
    assert r["readings_primary"]["kappa_F"].startswith("not read: the stated value")
    assert r["failure_modes"]["state"] == "not read: probe mass"
    assert _one(mass={("Km", "pred"): 0.2})["readings_primary"]["kappa_K"] == "not read: readout mass"
    assert _one(mass={("L0", "pred", "swapped"): 0.2})["mass"]["L0|pred"]["ok"]   # X2's own rule for L0


def test_resid_reading_branches():
    assert A.resid_reading([0.05, 0.2]) == "present" and A.resid_reading([-0.2, -0.05]) == "reversed"
    assert A.resid_reading([0.001, 0.01]) == "negligible (within 0.02)" and A.resid_reading([-0.1, 0.1]) == "not determined"
    assert A.resid_reading([float("nan"), 1]).startswith("not read")


def test_zone_branches():
    assert A.zone([-2, -1]) == "reversed" and A.zone([-0.2, 0.2]) == "removed" and A.zone([0.3, 0.7]) == "partly kept"
    assert A.zone([0.8, 1.2]) == "kept" and A.zone([1.3, 9]) == "larger"
    assert A.zone([-3, 0.1]) == "undecided (reversed / removed)"
    assert A.zone([float("nan"), 1]).startswith("not read")
    assert A.both("kept", "kept") == "kept" and A.both("kept", "removed").startswith("not determined")
    assert A.both("undecided (removed / kept)", "undecided (removed / kept)").startswith("not determined")


def test_account_every_row():
    S_, M_, N = "does not move with the line", "moves with the line", "not determined"
    ac = lambda k, be, pl, pr, resid="present", kfi="removed": A.account(k, be, pl, pr, resid, kfi)
    assert ac("removed", "kept", S_, S_) == "stating the deciding value removes the goal effect"
    assert "part of" in ac("partly kept", "kept", S_, S_) and "uniform drop" in ac("partly kept", "kept", S_, S_)
    assert "reverses" in ac("reversed", "kept", S_, S_)
    for k in ("removed", "partly kept"):
        assert "a 'no' in the list" in ac(k, "kept", S_, S_, kfi="kept") and "a 'no' in the list" not in ac(k, "kept", S_, S_, kfi="not read: x")
    nr = "not read: no goal effect above zero in the denominator (Fm)"
    assert ac(nr, "removed", N, N).startswith("the block alone") and ac(nr, "not determined", N, N).startswith("not determined")
    for k in ("kept", "larger"):
        assert "by itself" in ac(k, "removed", S_, S_) and "by itself" in ac(k, "shrunk", S_, S_)
        assert "own share is not determined" in ac(k, "not determined", S_, S_)
        assert "no shift above a quarter" in ac(k, "kept", S_, S_)
        assert "placebo answer" in ac(k, "kept", M_, S_) and "location answer" in ac(k, "kept", S_, M_)
        assert "is not determined" in ac(k, "kept", N, S_)
    nd = "not determined (nats: kept; probability: removed)"
    assert "no longer moves the predicted probability" in ac(nd, "kept", S_, S_, resid="negligible (within 0.02)")
    assert ac(nd, "kept", S_, S_).startswith("a residual effect remains")
    assert ac(nd, "kept", S_, S_, resid="not determined").startswith("not determined")
    assert ac("not read: readout mass", "kept", S_, S_, resid="negligible (within 0.02)").startswith("not determined (not read")


def test_block_reading_branches():
    def br(n, p, l0=(1, 2)):
        iv = {"E_L0": l0, "PS_L0": l0, "beta_Fm": n, "betap_Fm": p}
        return A.block_reading({k: {"x": list(v)} for k, v in iv.items()}, "Fm", "x")
    assert br((0, 0.2), (0, 0.2)) == "removed" and br((0.2, 0.3), (0.1, 0.7)) == "shrunk" and br((-2, -1), (-2, -1)) == "shrunk"
    assert br((0.8, 2), (0.75, 1)) == "kept" and br((0.7, 0.8), (0.8, 0.9)) == "not determined"
    assert br((0.8, 0.9), (0.1, 0.2)) == "not determined" and br((0.8, 0.9), (0.8, 0.9), l0=(-1, 1)).startswith("not read")
    assert br((float("nan"), 1), (0.8, 0.9)).startswith("not read")


def test_specificity_branches():
    def sp(n, p, e=(1, 2)):
        return A.specificity({k: {"x": list(v)} for k, v in {"E_F": e, "PS_F": e, "GPr_placebo_F": n, "GPrp_placebo_F": p}.items()}, "placebo", "x")
    assert sp((-0.1, 0.2), (-0.2, 0.1)).startswith("does not") and sp((0.3, 0.5), (-0.1, 0.1)).startswith("moves")
    assert sp((-0.1, 0.1), (0.3, 0.4)).startswith("moves") and sp((-0.1, 0.4), (0, 0.1)) == "not determined"
    assert sp((-0.9, -0.5), (0, 0.1)) == "not determined" and sp((0, 0.1), (0, 0.1), e=(-1, 1)) == "not read"


def test_planted_interpretations():
    all4 = {"L0": 3.0, "Fm": 3.0, "F": 3.0, "Fi": 3.0}
    r = _one(effect=all4)["interpretation"]
    assert r["account"].startswith("neither the block nor") and "no shift above a quarter" in r["account"]
    assert r["controls_agree"] is True
    assert "placebo answer" in _one(effect=all4, placebo=3.0)["interpretation"]["account"]
    assert "location answer" in _one(effect=all4, goal_probe=3.0)["interpretation"]["account"]
    assert "by itself" in _one(effect={"L0": 4.0, "Fm": 1.0, "F": 1.0})["interpretation"]["account"]
    r = _one(effect={"F": 2.4}, failF=-12.0)["interpretation"]
    assert "no longer moves the predicted probability" in r["account"]
    assert _one(effect={"Fi": 0.0})["interpretation"]["controls_agree"] == "not informative"
    r = _one(effect={"Fm": 2.4, "F": 0.2, "Fi": 0.2})["interpretation"]
    assert "a 'no' in the list" in r["account"] and r["sufficient_statistics_kappa_Q"] != ""
    r = _one(effect={"Fm": 2.4, "F": 2.4, "Fi": 0.3})["interpretation"]
    assert r["controls_agree"] is False


def test_planted_failure_modes():
    fm = lambda **kw: _one(**kw)["failure_modes"]
    ok = fm(fail=-3.0)
    assert ok["state"].startswith("the location answer discriminates") and ok["retrieval"].startswith("no retrieval gap")
    assert ok["application"] == "the prediction follows the stated values"
    il = fm(probe_L0=0.0)
    assert il["state"].startswith("information loss") and il["retrieval"].startswith("not read")
    af = fm(failF=3.0)
    assert af["application"].startswith("application failure") and "stating the rule" not in af["application"]
    d = _synth(failF=3.0)
    for i in range(200):
        d["v"][(f"mfail{i}", "FR", "pred", "absent")] = -3.0
    assert _run({M1: d})["per_model"][M1]["failure_modes"]["application"].endswith("stating the rule lowers that share")
    d = _synth(fail=-3.0)
    rng = np.random.default_rng(5)
    for i in range(200):
        d["v"][(f"twin{i}", "L0", "pred", "absent")] = rng.normal(-3, 3)   # raw-history prediction barely discriminates
    assert _run({M1: d})["per_model"][M1]["failure_modes"]["retrieval"].startswith("retrieval failure")
    assert fm(fail=-3.0, twinFi=-3.0)["word_reading"].startswith("any unmet listed line")
    assert "does not lower" in ok["word_reading"]
    assert fm(probe_F=-3.0)["application"].startswith("not read")


def test_secondary_model_and_claim_set():
    items = _synth_items()
    data = {M1: _synth(M1, items=items), SEC: _synth(SEC, items=items)}
    r = A.analyse(items, data, {M1: PASS, M2: PASS, SEC: {"pass": False}}, b=50)
    s = r["per_model"][SEC]
    assert s["readings_primary"] == {} and not s["in_claim_set"] and "kappa_Q" not in s["quantities"]
    assert s["quantities"]["kappa_F"]["est"] == pytest.approx(0.5, abs=0.05)
    assert r["claim_set_as_designed"] and r["outcome"] == "read"
    assert not A.analyse(items, data, {M1: PASS}, b=20)["claim_set_as_designed"]
    none = A.analyse(items, {M1: dict(data[M1], complete=False)}, {M1: PASS, M2: PASS}, b=20)
    assert none["outcome"] == "no complete model"
    assert A.analyse(items, {SEC: data[SEC]}, {M1: PASS, M2: PASS}, b=20)["outcome"] == "no complete claim model"


def test_claim_gate_is_x2s(items):
    """On X2's stored raw-history scores: Qwen3-8B and OLMo-2 pass, Llama and Mistral do not (x2_results.md section 3)."""
    root = os.environ.get("W3_X2_ROOT")
    if not root or len(items) < 600:
        pytest.skip("W3_X2_ROOT not set")
    hashes = {t["id"]: t["item_hash"] for t in items}
    c = A.claim_set({m: A.load_l0(Path(root), m, hashes) for m in P.MODELS}, P.pairs(items))
    assert tuple(m for m in P.MODELS if c[m]["pass"]) == P.PRIMARY_MODELS
    v, _, pr = A.load_l0(Path(root), "qwen3-8b", hashes)
    g = np.mean([v[(f["id"], "L0", "pred", "aligned")] - v[(f["id"], "L0", "pred", "swapped")] for f, _ in P.pairs(items)])
    assert pr == [] and abs(g - 13.49) < 0.01   # X2's published C1 in nats for Qwen on TextWorld


# ---------------- loading and provenance ----------------

def _disk(tmp_path, items, model, meta=None, drop=None, dup=False, badhash=False):
    from wf.research import x1
    root, x2 = tmp_path / "w3", tmp_path / "x2"
    d, xd = root / "runs" / model, x2 / "textworld" / "runs" / "chat" / model
    d.mkdir(parents=True); xd.mkdir(parents=True)
    rows = [{"transition_id": t["id"], "cond": c, "readout": r, "line": ln, "L": 1.0, "first_mass": 0.9,
             "n_prompt_tokens": 5, "item_hash": t["item_hash"]} for t in items for (c, r, ln) in P.units(t, model)]
    rows = rows[1:] if drop else rows
    rows += [rows[0]] if dup else []
    if badhash:
        rows[0] = {**rows[0], "item_hash": "other"}
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lv = {"yn_aligned": 3.0, "yn_swapped": -1.0, "yn_absent": 0.5, "aligned": 99.0}
    (xd / "scores.jsonl").write_text("".join(json.dumps({"transition_id": t["id"], "condition": c, "L": x, "first_mass": 0.8,
                                     "item_hash": t["item_hash"]}) + "\n" for t in items for c, x in lv.items()))
    good = {"commit": "C", "clean": True, "items_sha256": "S", "model": model, "revision": x1.chat_models()[model].revision,
            "limit": 0, "synthetic": False, "gpu": "NVIDIA L40S", "design": P.design_record()}
    (d / "run_meta.json").write_text(json.dumps({**good, **(meta or {})}))
    return A.load_model(root, x2, model, items, {"commit": "C", "items_sha": "S"})


def test_load_model_maps_lines_and_accepts_a_good_run(tmp_path):
    items = P.scored(_items(), 2)
    d = _disk(tmp_path, items, M1)
    assert d["complete"] and d["problems"] == []
    i = items[0]["id"]
    assert [d["v"][(i, "L0", "pred", ln)] for ln in ("aligned", "swapped", "absent")] == [3.0, -1.0, 0.5]


@pytest.mark.parametrize("kw", [{"drop": True}, {"dup": True}, {"badhash": True}] +
                         [{"meta": {k: x}} for k, x in (("commit", "other"), ("clean", False), ("items_sha256", "o"),
                                                         ("revision", "o"), ("limit", 6), ("synthetic", True),
                                                         ("gpu", "A40"), ("design", {}), ("model", "o"))])
def test_load_model_refuses_bad_runs(tmp_path, kw):
    assert not _disk(tmp_path, P.scored(_items(), 2), M1, **kw)["complete"]


def test_missing_x2_scores_make_a_model_incomplete(tmp_path):
    items = P.scored(_items(), 2)
    _disk(tmp_path, items, M1)
    (tmp_path / "x2" / "textworld" / "runs" / "chat" / M1 / "scores.jsonl").unlink()
    d = A.load_model(tmp_path / "w3", tmp_path / "x2", M1, items)
    assert not d["complete"] and d["n_missing"] == 3 * len(items)


def test_report_and_metrics_written(tmp_path):
    items = _synth_items()
    met = A.analyse(items, {M1: _synth(items=items), SEC: dict(_synth(SEC, items=items), complete=False)},
                    {M1: PASS, M2: PASS}, b=50)
    met.update(synthetic=True, gate={"run_secondary": False})
    A.write(tmp_path, met)
    txt = (tmp_path / "report.md").read_text()
    assert "SYNTHETIC" in txt and "**partly kept**" in txt and "the smoke gate did not release" in txt
    assert met["per_model"][M1]["interpretation"]["account"] in txt
    assert (tmp_path / "SHA256SUMS").read_text().count("  ") == 2
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["per_model"][M1]["quantities"]["kappa_F"]["est"] == pytest.approx(0.5, abs=0.05)


# ---------------- gate and scorer ----------------

def _write_smoke(root, x2_root, items, model, **bad):
    d = root / "smoke" / model
    d.mkdir(parents=True)
    x2d = x2_root / "textworld" / "runs" / "chat" / model
    x2d.mkdir(parents=True, exist_ok=True)
    rows, x2rows = [], []
    for t in items:
        for (c, r, ln) in P.units(t, model, smoke=True):
            rows.append({"transition_id": t["id"], "condition": P.key(c, r, ln), "cond": c, "readout": r, "line": ln,
                         "L": 1.0, "first_mass": bad.get("mass", 0.99), "item_hash": bad.get("hash", t["item_hash"])})
            if c == "L0" and r == "pred":
                x2rows.append({"transition_id": t["id"], "condition": "yn_" + ln, "L": 1.0 + bad.get("shift", 0.0),
                               "item_hash": t["item_hash"]})
    if bad.get("drop"):
        rows = rows[1:]
    if bad.get("nan"):
        rows[0]["L"] = None
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (x2d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in x2rows))
    (d / "run_meta.json").write_text(json.dumps({"commit": bad.get("commit", "C"), "clean": bad.get("clean", True),
                                                 "gpu": bad.get("gpu", "NVIDIA L40S"), "items_sha256": bad.get("sha", "S")}))
    if not bad.get("notok"):
        (d / "tokenization_checks_1.json").write_text(json.dumps({"ok": bad.get("tok", True)}))
    (d / "timing.jsonl").write_text(json.dumps({"load_and_checks_s": 60, "score_s": bad.get("score_s", 30), "n_scored": 300}) + "\n")


BAD = [{"shift": 0.2}, {"drop": True}, {"nan": True}, {"hash": "o"}, {"mass": 0.1}, {"commit": "o"}, {"clean": False},
       {"gpu": "A40"}, {"sha": "o"}, {"notok": True}, {"tok": False}, {"score_s": 1e6}]


@pytest.mark.parametrize("bad", [{}] + BAD, ids=lambda b: str(b))
def test_gate_each_criterion(tmp_path, bad):
    from wf.research.w3 import gate as Gt
    all_items = _items()
    items = P.scored(all_items, 2)
    for where in ("primary", "secondary"):
        root, x2 = tmp_path / f"r{where}", tmp_path / f"x{where}"
        target = (P.PRIMARY_MODELS if where == "primary" else P.SECONDARY_MODELS)[1]
        for m in P.MODELS:
            _write_smoke(root, x2, items, m, **(bad if m == target else {}))
        g = Gt.evaluate(root, x2, all_items, "S", "C", 2, wall_a=1.6, wall_b=0.8)
        want = (True, True) if not bad else ((False, False) if where == "primary" else (True, False))
        assert (g["pass"], g["run_secondary"]) == want, (where, bad, g["problems"])
        assert "effect" not in json.dumps(g).lower()


def test_gate_removes_an_old_verdict_on_error(tmp_path):
    from wf.research.w3 import gate as Gt
    out = tmp_path / "gate.json"
    out.write_text(json.dumps({"pass": True}))
    rc = Gt.main(["--root", str(tmp_path), "--items", str(tmp_path / "missing"), "--items-sha", "S", "--x2-root", "x",
                  "--commit", "C", "--limit", "2", "--wall-a", "1", "--wall-b", "1", "--out", str(out)])
    assert rc == 1 and json.loads(out.read_text())["pass"] is False


def test_scorer_mock_resume(tmp_path, monkeypatch):
    """Mock scoring writes one line per unit; a resumed run scores only what is missing, whether the killed job left
    half a line or a whole line without its newline."""
    import hashlib

    from wf.research.w3 import frozen, score
    src = tmp_path / "items.jsonl"
    src.write_text(FIX.read_text())
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(frozen, "expected", lambda: {"items_sha256": sha, "design_sha256": P.design_record()["sha256"]})
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    out = tmp_path / "runs_mock"
    for model in (M1, SEC):
        args = ["--model", model, "--items", str(src), "--items-sha", sha, "--out-root", str(out), "--limit", "2"]
        assert score.main(args) == 0
        sp = out / "smoke" / model / "scores.jsonl"
        full = sp.read_text()
        n = sum(len(P.units(t, model, smoke=True)) for t in P.scored(_items(), 2))
        keys = lambda: [(r["transition_id"], r["condition"]) for r in map(json.loads, sp.read_text().splitlines())]
        assert len(keys()) == len(set(keys())) == n
        for tail in (full + '{"truncated": ', "\n".join(full.splitlines()[:-3])):
            sp.write_text(tail)
            assert score.main(args) == 0
            assert len(keys()) == len(set(keys())) == n
