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


def test_masked_blocks_differ_only_in_the_deciding_value(items):
    for t in items:
        for c in ("K", "Q", "F"):
            a, b = _blk(t, c).splitlines(), _blk(t, c + "m").splitlines()
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            assert len(a) == len(b) and len(diff) == 1, (t["id"], c)
            assert diff[0][1].endswith(P.MASK)


def test_masked_block_carries_no_pair_information(items):
    """Km, Qm, Fm: whatever remains does not tell the twin from its failure (the failure's history may add a room)."""
    for f, t in P.pairs(items):
        assert _blk(f, "Fm") == _blk(t, "Fm")
        assert _blk(f, "Qm") == _blk(t, "Qm")
        kf, kt = set(_blk(f, "Km").splitlines()), set(_blk(t, "Km").splitlines())
        assert kt <= kf  # the failure may list one more room (moved into an unseen room)


def test_known_state_blocks_mention_only_what_the_history_mentions(items):
    for t in items:
        body = "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))
        y = t["swapped_goal_object"]
        for c in ("K", "Km", "Q", "Qm", "F", "Fm", "FR", "Fonly"):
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
        head = P.HEADER["K" if c in ("K", "Km") else "Q" if c in ("Q", "Qm") else "P" if c == "P" else "F"]
        assert all(head in u for u in users)


def test_units_and_design_counts(items):
    f, t = P.pairs(items)[0]
    assert len(P.units(f)) == 9 * 3 + 4 and len(P.units(t)) == 9 + 4
    assert len(P.units(f, smoke=True)) == 31 + 3 and len(P.units(t, smoke=True)) == 13 + 1


# ---------------- analysis: planted effects ----------------

def _synthetic(n_pairs=240, n_worlds=120, seed=0, acct="residual", **kw):
    """Items and per-model data with a planted account. g = aligned - swapped on failures (nats)."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_pairs):
        g = f"w{i % n_worlds}"
        for s, pre in (("mfail", "m"), ("twin", "t")):
            items.append({"id": f"{pre}{i}", "pair_id": f"p{i:04d}", "item_set": s, "game_id": g, "item_hash": "h", "action": "take x from h", "history_text": "room\n> look\n"
                          + ("the h" if s == "twin" else "nothing")})
    G = rng.normal(kw.get("G", 2.0), 1.5, n_pairs)
    keep = {"residual": dict.fromkeys(P.CONDS, 1.0),
            "removed": {**dict.fromkeys(P.CONDS, 1.0), "K": 0.0, "Q": 0.0, "F": 0.0, "FR": 0.0, "Fonly": 0.0, "P": 0.0},
            "partial": {**dict.fromkeys(P.CONDS, 1.0), "F": 0.5, "K": 0.5},
            "larger": {**dict.fromkeys(P.CONDS, 1.0), "F": 2.0, "K": 2.0},
            "undecided": {**dict.fromkeys(P.CONDS, 1.0), "F": 0.75, "K": 0.75},
            "none": dict.fromkeys(P.CONDS, 0.0)}[kw.get("keep", acct if acct in ("residual", "removed", "partial",
                                                                                    "larger", "undecided", "none")
                                                         else "residual")]
    noise = kw.get("noise", 0.3)
    v, mass = {}, {}
    fail0 = kw.get("fail_level", -3.0)
    for i in range(n_pairs):
        f, t = f"m{i}", f"t{i}"
        for c in P.CONDS:
            base = fail0
            if acct == "app_fail" and c in ("F", "Fm", "FR", "Fonly"):
                base = 2.0
            if acct == "retrieval" and c in ("L0", "Km", "Qm", "Fm", "K"):
                base = rng.normal(0.0, 3.0)
            gi = keep[c] * G[i] + rng.normal(0, noise)
            v[(f, c, "pred", "aligned")] = base + gi / 2
            v[(f, c, "pred", "swapped")] = base - gi / 2
            v[(f, c, "pred", "absent")] = base + rng.normal(0, 0.3)
            tw = 3.0 if not (acct == "incompetent" and c == "L0") else fail0
            v[(t, c, "pred", "absent")] = tw + rng.normal(0, 0.3)
            if acct == "incompetent" and c == "L0":
                v[(t, c, "pred", "absent")] = v[(f, c, "pred", "absent")] + rng.normal(0, 0.01)
            for k in [(f, c, "pred", ln) for ln in P.LINES] + [(t, c, "pred", "absent")]:
                mass[k] = 0.2 if (acct == "lowmass" and c == "F") else 0.99
        for c in P.PROBE_CONDS:
            good = not (acct == "info_loss" and c == "L0") and not (acct == "unread" and c == "F")
            pf, pt = (-3.0, 3.0) if good else (0.0, 0.0)
            v[(f, c, "probe", "absent")] = pf + rng.normal(0, 0.5)
            v[(t, c, "probe", "absent")] = pt + rng.normal(0, 0.5)
            mass[(f, c, "probe", "absent")] = mass[(t, c, "probe", "absent")] = 0.99
    data = {"v": v, "mass": mass, "ntok": {}, "complete": True, "n_missing": 0, "missing_examples": [],
            "problems": [], "n_problems": 0}
    return items, data


def _run(acct, **kw):
    items, data = _synthetic(acct=acct, **kw)
    return A.analyse(items, {"m": data}, b=200)


def test_planted_residual():
    r = _run("residual")["per_model"]["m"]
    assert r["readings_primary"] == {"kappa_F": "kept", "kappa_K": "kept", "resid_dz_F": "present"}
    assert r["failure_modes"]["application"].startswith("applied")


def test_planted_removed():
    r = _run("removed")["per_model"]["m"]
    assert r["readings_primary"]["kappa_F"] == "removed" and r["readings_primary"]["kappa_K"] == "removed"
    assert r["readings_primary"]["resid_dz_F"] == "not determined"
    assert r["readings_secondary"]["rho_FR"].startswith("not read")  # E_F about zero: denominator not above zero


def test_planted_partial_larger_undecided():
    assert _run("partial")["per_model"]["m"]["readings_primary"]["kappa_F"] == "partly kept"
    assert _run("larger")["per_model"]["m"]["readings_primary"]["kappa_F"] == "larger"
    u = _run("undecided", noise=6.0)["per_model"]["m"]["readings_primary"]["kappa_F"]
    assert u.startswith("undecided"), u


def test_planted_no_effect_not_read():
    r = _run("none")["per_model"]["m"]["readings_primary"]
    assert r["kappa_F"].startswith("not read: no goal effect")
    assert r["resid_dz_F"] in ("not determined", "negative")


def test_planted_negative_residual():
    r = _run("residual", G=-2.0)
    # a negative effect everywhere: the denominator is not above zero, the residual reads negative
    p = r["per_model"]["m"]["readings_primary"]
    assert p["resid_dz_F"] == "negative" and p["kappa_F"].startswith("not read")


def test_planted_incompetent_model_is_secondary():
    r = _run("incompetent")
    assert r["claim_set"] == [] and r["outcome"] == "no competent model"
    assert "secondary" in r["per_model"]["m"]["readings_secondary"]["resid_dz_F"]


def test_planted_failure_modes():
    il = _run("info_loss")["per_model"]["m"]["failure_modes"]
    assert il["state"].startswith("information loss")
    af = _run("app_fail")["per_model"]["m"]["failure_modes"]
    assert af["application"].startswith("application failure")
    rf = _run("retrieval")["per_model"]["m"]["failure_modes"]
    assert rf["retrieval"].startswith("retrieval failure"), rf
    ok = _run("residual")["per_model"]["m"]["failure_modes"]
    assert ok["retrieval"].startswith("no retrieval gap") and ok["state"].startswith("state recovered")


def test_planted_unread_fact_and_low_mass():
    r = _run("unread")["per_model"]["m"]
    assert r["readings_primary"]["kappa_F"].startswith("not read: the stated fact is not read")
    assert r["failure_modes"]["application"].startswith("not assessable")
    lm = _run("lowmass")["per_model"]["m"]["readings_primary"]
    assert lm["kappa_F"] == "not read: readout mass" and lm["resid_dz_F"] == "not read: readout mass"


def test_zone_and_holm():
    assert A.zone([0.1, 0.2]) == "removed"
    assert A.zone([0.2, 0.8]) == "undecided (removed / partly kept / kept)"
    assert A.zone([1.3, 2.0]) == "larger"
    h = A.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h == {"a": 0.03, "b": 0.04, "c": 0.5}


def test_incomplete_model_excluded():
    items, data = _synthetic()
    data2 = dict(data, complete=False, n_missing=3)
    r = A.analyse(items, {"m": data, "x": data2}, b=50)
    assert r["models_complete"] == ["m"] and "x" not in r["per_model"]


def test_primary_level_is_bonferroni_over_claim_models():
    items, data = _synthetic()
    r = A.analyse(items, {"m": data, "n": data}, b=50)
    assert abs(r["primary_level"] - (1 - 0.05 / 6)) < 1e-12


def test_report_and_metrics_written(tmp_path):
    items, data = _synthetic()
    met = A.analyse(items, {"m": data}, b=50)
    met["synthetic"] = True
    A.write(tmp_path, met)
    txt = (tmp_path / "report.md").read_text()
    assert "SYNTHETIC" in txt and "kept" in txt
    assert (tmp_path / "SHA256SUMS").read_text().count("  ") == 2
    json.loads((tmp_path / "metrics.json").read_text())


def test_known_subset_and_claim_matches_x1_competence():
    """The claim-set rule equals X2's (x1.competence on the yes/no readout)."""
    from wf.research import x1
    items, data = _synthetic()
    r = A.analyse(items, {"m": data}, b=20)
    pairs = P.pairs(items)
    vals = {"yn": {(i, ln): x for (i, c, rd, ln), x in data["v"].items() if c == "L0" and rd == "pred"},
            "yn_mass": {(i, ln): x for (i, c, rd, ln), x in data["mass"].items() if c == "L0" and rd == "pred"}}
    xp = [(f, t) for f, t in pairs]
    # x1.competence expects every line on twins too; give twins the neutral value under all lines
    for _, t in xp:
        for ln in ("aligned", "swapped"):
            vals["yn"][(t["id"], ln)] = vals["yn"][(t["id"], "absent")]
            vals["yn_mass"][(t["id"], ln)] = 0.99
    comp = x1.competence(vals, xp)["yn"]
    assert comp["pass"] == r["per_model"]["m"]["competence"]["L0"]["pass"]
    assert abs(comp["auc_neutral"] - r["per_model"]["m"]["competence"]["L0"]["auc_neutral"]) < 1e-12


# ---------------- gate and scorer ----------------

def _write_smoke(root, x2_root, items, model, commit, repro_shift=0.0):
    d = root / "smoke" / model
    d.mkdir(parents=True)
    x2d = x2_root / "textworld" / "runs" / "chat" / model
    x2d.mkdir(parents=True, exist_ok=True)
    with (d / "scores.jsonl").open("w") as fh, (x2d / "scores.jsonl").open("w") as gx:
        for t in items:
            for (c, r, ln) in P.units(t, smoke=True):
                L = 1.0
                fh.write(json.dumps({"transition_id": t["id"], "condition": P.key(c, r, ln), "cond": c, "readout": r,
                                     "line": ln, "L": L, "first_mass": 0.99, "item_hash": t["item_hash"]}) + "\n")
                if c == "L0":
                    gx.write(json.dumps({"transition_id": t["id"], "condition": "yn_" + ln, "L": L + repro_shift,
                                         "first_mass": 0.99, "item_hash": t["item_hash"]}) + "\n")
    (d / "run_meta.json").write_text(json.dumps({"commit": commit, "clean": True, "gpu": "NVIDIA L40S",
                                                 "items_sha256": "S"}))
    (d / "tokenization_checks_1.json").write_text(json.dumps({"ok": True}))
    (d / "timing.jsonl").write_text(json.dumps({"load_and_checks_s": 60, "score_s": 30, "n_scored": 300}) + "\n")


def test_gate_pass_and_fail(tmp_path):
    from wf.research.w3 import gate as Gt
    all_items = _items()
    items = P.scored(all_items, 2)
    for shift, want in ((0.0, True), (0.2, False)):
        root, x2 = tmp_path / f"r{shift}", tmp_path / f"x{shift}"
        for m in Gt.PRIMARY_JOB + Gt.SECONDARY_JOB:
            _write_smoke(root, x2, items, m, "C", repro_shift=shift)
        g = Gt.evaluate(root, x2, all_items, "S", "C", 2, wall_a=2.0, wall_b=2.0)
        assert g["pass"] is want, g["problems"]
    g = Gt.evaluate(tmp_path / "r0.0", tmp_path / "x0.0", all_items, "S", "C", 2, wall_a=0.001, wall_b=2.0)
    assert g["pass"] is False  # the cost stop rule
    g = Gt.evaluate(tmp_path / "r0.0", tmp_path / "x0.0", all_items, "S", "OTHER", 2, wall_a=2.0, wall_b=2.0)
    assert g["pass"] is False  # smoke at another commit


def test_scorer_mock_resume(tmp_path, monkeypatch):
    """Mock scoring writes one line per unit and a resumed run scores nothing again; a truncated line is dropped."""
    import hashlib

    from wf.research.w3 import frozen, score
    src = tmp_path / "items.jsonl"
    src.write_text(FIX.read_text())
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(frozen, "expected", lambda: {"items_sha256": sha, "design_sha256": P.design_record()["sha256"]})
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    out = tmp_path / "runs_mock"
    args = ["--model", "qwen3-8b", "--items", str(src), "--items-sha", sha, "--out-root", str(out), "--limit", "2"]
    assert score.main(args) == 0
    sp = out / "smoke" / "qwen3-8b" / "scores.jsonl"
    n = len(sp.read_text().splitlines())
    assert n == sum(len(P.units(t, smoke=True)) for t in P.scored(_items(), 2))
    sp.write_text(sp.read_text() + '{"truncated": ')
    assert score.main(args) == 0
    assert len(sp.read_text().splitlines()) == n
