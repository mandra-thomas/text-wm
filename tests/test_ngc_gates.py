"""NGC4666 gates (design EXP2, sections 6, 7 and 11 "Gates" / "Deliberate bugs") on planted mock runs.

Each injected failure must give "not assessable" for exactly its stated scope and never a reading:
G0 (a missing item, a dropped game, swapped condition labels, an incomplete job without a budget stop) -> the whole
run; mixed required fingerprint fields, G1, G2 (each endpoint and the target's SHA) and a core job stopped at the
budget cap -> the model; G1b -> the model's two-candidate readout; G4 -> only the yes/no contrasts using the failing
condition; a bracket job stopped at the budget cap -> the model's bracket estimands. CUDA driver or host differences
must not trigger anything. G5 changes the routine only.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wf.research.ngc import analysis as An
from wf.research.ngc import gates as Gt
from wf.research.ngc import mock as M
from wf.research.ngc import params as P
from wf.research.ngc import runner as R
from wf.research.ngc.params import ALL_CONDITIONS, BRACKET, CORE, READOUTS

MODELS2 = ("qwen3-8b", "llama3.1-8b")
B_TEST = 200


def _params(tmp_path: Path, M4: str = "excluded") -> P.Params:
    p = tmp_path / "A1.json"
    p.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 100.0}))
    with pytest.MonkeyPatch.context() as mp:  # the values fixed in the note (params.FROZEN_*; M4 since revision 4)
        mp.setattr(P, "FROZEN_G5_CACHED_ROUTINE", "offered")
        mp.setattr(P, "FROZEN_ZONE_BOUNDS", (-0.25, 0.25, 0.75, 1.25))
        mp.setattr(P, "FROZEN_DECISION_LEVEL", 1 - 0.05 / 3)
        mp.setattr(P, "FROZEN_M4", M4)
        return P.load_params(p)


def psha(i: str, set_: str, c: str, r: str) -> str:
    return hashlib.sha256(f"{i}|{set_}|{c}|{r}".encode()).hexdigest()


@pytest.fixture(scope="module")
def base():
    """One planted dataset per model (the same items and games), rows for every condition."""
    out = {}
    for k, m in enumerate(MODELS2):
        d = M.simulate({r: M.stored_truth(m, r, role=0.5) for r in READOUTS}, seed=k)
        rows = M.to_rows(d, m, ALL_CONDITIONS)
        for r in rows:
            r["prompt_sha256"] = psha(r["id"], r["set"], r["cond"], r["readout"])
        out[m] = (d, rows)
    fails, succs = M.item_lists(out[MODELS2[0]][0])
    return out, fails, succs


def make_run(tmp_path, monkeypatch, base, bracket=False, edit_rows=None, status=None, stored_edit=None,
             patch_sha=True, models=MODELS2, data=None):
    """Write core (and bracket) jobs and G2 targets; `edit_rows[m](rows) -> rows`; `status[(job, m)]`;
    `stored_edit[m](record) -> record`. Returns (assess output, failures, successes, out root, stored paths)."""
    out, fails, succs = base
    root = tmp_path / "out"
    stored = {}
    for m in models:
        rows = [dict(r) for r in (data or {}).get(m, out[m][1])]
        rows_true = rows
        if edit_rows and m in edit_rows:
            rows = edit_rows[m](rows)
        core = [r for r in rows if r["cond"] in CORE]
        M.write_job(root, "core", m, core, (status or {}).get(("core", m), "complete"))
        if bracket:
            br = [r for r in rows if r["cond"] in BRACKET]
            M.write_job(root, "bracket", m, br, (status or {}).get(("bracket", m), "complete"))
        sp = tmp_path / "stored" / P.MODELS[m].stored_run / "shard_00_of_01" / "scoring.jsonl"
        sha = M.write_stored_target(rows_true, m, sp, (stored_edit or {}).get(m))
        if patch_sha:
            monkeypatch.setitem(P.MODELS, m, replace(P.MODELS[m], stored_sha256=sha))
        stored[m] = sp
    A = Gt.assess(root, list(models), bracket, fails, succs, stored)
    return A, fails, succs, root, stored


def analyse(tmp_path, root, stored, fails, succs, bracket=False, models=MODELS2):
    params = _params(tmp_path)
    metrics, per_item = An.run(params, root, list(models), bracket, fails, succs, stored, None, B=B_TEST)
    return metrics, per_item


def readings(metrics, m):
    """Every primary reading kind of model m, per readout."""
    return {r: {e: v["reading"]["kind"] for e, v in metrics["models"][m]["readouts"][r]["primaries"].items()}
            for r in READOUTS}


def all_not_assessable(metrics, m):
    return all(k == "not assessable" for r in readings(metrics, m).values() for k in r.values())


def any_reading(metrics, m):
    return any(k in ("decided", "two-zone", "not determined") for r in readings(metrics, m).values() for k in r.values())


# ---------------- the clean run ----------------

def test_clean_run_is_assessable_and_read(tmp_path, monkeypatch, base):
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, bracket=True)
    assert A["G0"]["pass"], A["G0"]["problems"][:3]
    for m in MODELS2:
        info = A["models"][m]
        assert info["status"] == "assessable" and info["bracket"]["status"] == "assessable"
        assert info["gates"]["G2"]["pass"] and abs(info["gates"]["G2"]["a_G_diff"]) < 1e-12
        assert info["yn_not_readable_conditions"] == []
    metrics, per_item = analyse(tmp_path, root, stored, f, s, bracket=True)
    for m in MODELS2:
        assert readings(metrics, m)["cand"]["role"] == "decided"
        assert metrics["models"][m]["readouts"]["cand"]["primaries"]["role"]["reading"]["label"] == "partial"
        assert "single_assertion_pair" in metrics["models"][m]["readouts"]["cand"]["bracket"]
    assert {r["model"] for r in per_item} == set(MODELS2)


# ---------------- G0: whole run ----------------

def test_missing_item_fails_g0_for_the_whole_run(tmp_path, monkeypatch, base):
    drop = base[1][5]["id"]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={
        "llama3.1-8b": lambda rows: [r for r in rows if not (r["id"] == drop and r["cond"] == "no_task"
                                                             and r["readout"] == "yn")]})
    assert not A["G0"]["pass"] and any("missing" in p for p in A["G0"]["problems"])
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    for m in MODELS2:  # the other model too: G0 is the whole run
        assert A["models"][m]["status"] == "not assessable"
        assert all_not_assessable(metrics, m) and not any_reading(metrics, m)


def test_dropped_game_is_caught(tmp_path, monkeypatch, base):
    g = base[1][0]["game_id"]
    A, *_ = make_run(tmp_path, monkeypatch, base, edit_rows={
        "qwen3-8b": lambda rows: [r for r in rows if r["game_id"] != g]})
    assert not A["G0"]["pass"] and any("missing" in p for p in A["G0"]["problems"])


def test_duplicate_row_and_wrong_item_hash_fail_g0(tmp_path, monkeypatch, base):
    def dup(rows):
        rows = rows + [dict(rows[0])]
        rows[1] = {**rows[1], "item_hash": "0" * 16}
        return rows
    A, *_ = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": dup})
    assert not A["G0"]["pass"]
    assert any("duplicate" in p for p in A["G0"]["problems"]) and any("hash" in p for p in A["G0"]["problems"])


def test_swapped_condition_labels_are_caught_by_the_prompt_hash(tmp_path, monkeypatch, base):
    i = base[1][3]["id"]

    def swap(rows):
        for r in rows:
            if r["id"] == i and r["cond"] in ("real", "swapped"):
                r["cond"] = "swapped" if r["cond"] == "real" else "real"
        return rows
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": swap})
    assert A["G0"]["pass"]  # complete and hashed: only the prompt check sees it
    A2 = Gt.assess(root, list(MODELS2), False, f, s, stored, expected_sha=psha)
    assert not A2["G0"]["pass"] and sum("differ from the builder" in p for p in A2["G0"]["problems"]) == 4


def test_incomplete_core_job_without_budget_stop_fails_g0(tmp_path, monkeypatch, base):
    A, *_ = make_run(tmp_path, monkeypatch, base, status={("core", "qwen3-8b"): "stopped"})
    assert not A["G0"]["pass"]
    assert all(A["models"][m]["status"] == "not assessable" for m in MODELS2)


# ---------------- fingerprints: model ----------------

def test_mixed_required_fingerprint_makes_only_that_model_not_assessable(tmp_path, monkeypatch, base):
    def mix(rows):
        rows[7] = {**rows[7], "fingerprint": {**rows[7]["fingerprint"], "torch_build": "2.14.0|cuda=12.8"}}
        return rows
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"llama3.1-8b": mix})
    assert A["G0"]["pass"]
    assert A["models"]["llama3.1-8b"]["status"] == "not assessable"
    assert A["models"]["llama3.1-8b"]["fingerprint"]["mixed_required"] == ["torch_build"]
    assert A["models"]["qwen3-8b"]["status"] == "assessable"
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    assert all_not_assessable(metrics, "llama3.1-8b") and any_reading(metrics, "qwen3-8b")


def test_cuda_driver_or_host_difference_does_not_trigger(tmp_path, monkeypatch, base):
    def mix(rows):
        for k in range(0, len(rows), 2):
            rows[k] = {**rows[k], "fingerprint": {**rows[k]["fingerprint"], "cuda_driver": "575.0", "host": "node9"}}
        return rows
    A, *_ = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": mix})
    info = A["models"]["qwen3-8b"]
    assert A["G0"]["pass"] and info["status"] == "assessable" and info["fingerprint"]["pass"]
    assert set(info["fingerprint"]["recorded_differences"]) == {"cuda_driver", "host"}


# ---------------- budget cap (section 7) ----------------

def test_core_stopped_at_budget_cap_makes_only_that_model_not_assessable(tmp_path, monkeypatch, base):
    def half(rows):
        return rows[: len(rows) // 2]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": half},
                                     status={("core", "qwen3-8b"): "budget_cap"})
    assert A["G0"]["pass"]
    assert A["models"]["qwen3-8b"]["status"] == "not assessable" and A["rows"]["qwen3-8b"] == []
    assert A["models"]["llama3.1-8b"]["status"] == "assessable"
    metrics, per_item = analyse(tmp_path, root, stored, f, s)
    assert all_not_assessable(metrics, "qwen3-8b") and any_reading(metrics, "llama3.1-8b")
    assert {r["model"] for r in per_item} == {"llama3.1-8b"}  # partial scores are not analysed


def test_bracket_stopped_at_budget_cap_loses_only_the_bracket(tmp_path, monkeypatch, base):
    def half_bracket(rows):
        br = [r for r in rows if r["cond"] in BRACKET]
        return [r for r in rows if r["cond"] not in BRACKET] + br[: len(br) // 3]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, bracket=True, edit_rows={"qwen3-8b": half_bracket},
                                     status={("bracket", "qwen3-8b"): "budget_cap"})
    assert A["G0"]["pass"]
    q = A["models"]["qwen3-8b"]
    assert q["status"] == "assessable" and q["bracket"]["status"] == "not assessable"
    assert A["models"]["llama3.1-8b"]["bracket"]["status"] == "assessable"
    metrics, _ = analyse(tmp_path, root, stored, f, s, bracket=True)
    qc = metrics["models"]["qwen3-8b"]["readouts"]["cand"]
    assert qc["bracket"]["status"] == "not assessable" and qc["primaries"]["role"]["reading"]["kind"] == "decided"
    assert "single_assertion_pair" in metrics["models"]["llama3.1-8b"]["readouts"]["cand"]["bracket"]


# ---------------- G2 bridge: model ----------------

def _g2(A, m):
    return A["models"][m]["gates"]["G2"]


def test_g2_endpoint_a_outside_tolerance(tmp_path, monkeypatch, base):
    def shift(rec):  # stored real two-candidate scores 0.2 nats higher: G differs by 0.2 > 0.12
        return {**rec, "L": rec["L"] + 0.2} if rec["condition"] == "aligned" else rec
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, stored_edit={"qwen3-8b": shift})
    g = _g2(A, "qwen3-8b")
    assert g["checks"] == {"a": False, "b": True, "c": True} and abs(g["a_G_diff"] + 0.2) < 1e-9
    assert A["models"]["qwen3-8b"]["status"] == "not assessable" and A["models"]["llama3.1-8b"]["status"] == \
        "assessable"
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    assert all_not_assessable(metrics, "qwen3-8b") and any_reading(metrics, "llama3.1-8b")


def test_g2_endpoint_b_outside_tolerance(tmp_path, monkeypatch, base):
    def shift(rec):  # stored yes/no swapped 0.9 nats lower (no single score off by more than 1 nat)
        return {**rec, "L": rec["L"] - 0.9} if rec["condition"] == "yn_swapped" else rec
    A, *_ = make_run(tmp_path, monkeypatch, base, stored_edit={"llama3.1-8b": shift})
    g = _g2(A, "llama3.1-8b")
    assert g["checks"] == {"a": True, "b": False, "c": True}
    assert A["models"]["llama3.1-8b"]["status"] == "not assessable"


@pytest.mark.parametrize("share,ok", [(0.04, False), (0.02, True)])
def test_g2_fault_screen(tmp_path, monkeypatch, base, share, ok):
    ids = sorted({r["id"] for r in base[0]["qwen3-8b"][1] if r["set"] == "failure"})
    hit = set(ids[: int(round(share * len(ids)))])

    def fault(rec):  # neutral scores (both readouts) of `share` of items off by 3 nats: share/3 of item-conditions
        return {**rec, "L": rec["L"] + 3.0} if rec["transition_id"] in hit and "absent" in rec["condition"] else rec
    A, *_ = make_run(tmp_path, monkeypatch, base, stored_edit={"qwen3-8b": fault})
    g = _g2(A, "qwen3-8b")
    assert g["checks"]["a"] and g["checks"]["b"] and g["checks"]["c"] is ok
    assert abs(g["c_fault_share"] - len(hit) * 2 / (6 * len(ids))) < 1e-12
    assert (A["models"]["qwen3-8b"]["status"] == "assessable") is ok


def test_g2_target_with_another_sha_is_not_a_target(tmp_path, monkeypatch, base):
    A, *_ = make_run(tmp_path, monkeypatch, base, patch_sha=False)
    for m in MODELS2:
        assert not _g2(A, m)["pass"] and "not the recorded" in _g2(A, m)["reason"]
        assert A["models"][m]["status"] == "not assessable"


# ---------------- G4: yes/no contrasts with the failing condition ----------------

def test_yn_mass_collapse_under_one_condition(tmp_path, monkeypatch, base):
    d = M.simulate({r: M.stored_truth("qwen3-8b", r, role=0.5) for r in READOUTS}, seed=0,
                   mass_collapse={"real_both": 0.2})
    rows = M.to_rows(d, "qwen3-8b", ALL_CONDITIONS)
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, data={"qwen3-8b": rows})
    q = A["models"]["qwen3-8b"]
    assert A["G0"]["pass"] and q["status"] == "assessable"
    assert q["yn_not_readable_conditions"] == ["real_both"]
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    yn = metrics["models"]["qwen3-8b"]["readouts"]["yn"]
    cand = metrics["models"]["qwen3-8b"]["readouts"]["cand"]
    assert yn["primaries"]["role"]["reading"]["kind"] == "not assessable"
    assert cand["primaries"]["role"]["reading"]["kind"] == "decided"
    assert yn["secondary_shares"]["assert_share"]["reading"]["kind"] in ("decided", "two-zone", "not determined")
    assert yn["splits"]["balanced_vs_neutral"]["reading"] == "not assessable"
    assert yn["splits"]["G_vs_neutral"]["reading"] != "not assessable"
    assert metrics["models"]["qwen3-8b"]["robustness"]["role"] == "robustness not assessable"


# ---------------- G1 and G1b ----------------

def test_yn_competence_failure_makes_the_model_not_assessable(tmp_path, monkeypatch, base):
    def flat(rows):  # successes' yes/no scores like the failures': AUC about 0.5
        return [{**r, "L": r["L"] - 4.0} if r["set"] == "success" and r["readout"] == "yn" else r for r in rows]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": flat})
    q = A["models"]["qwen3-8b"]
    assert not q["gates"]["G1"]["checks"]["auc"] and q["status"] == "not assessable"
    assert A["models"]["llama3.1-8b"]["status"] == "assessable"
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    assert all_not_assessable(metrics, "qwen3-8b") and any_reading(metrics, "llama3.1-8b")


def test_two_candidate_auc_below_070_loses_only_that_readout(tmp_path, monkeypatch, base):
    def flat(rows):
        return [{**r, "L": r["L"] - 6.0} if r["set"] == "success" and r["readout"] == "cand" else r for r in rows]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"llama3.1-8b": flat})
    li = A["models"]["llama3.1-8b"]
    assert li["gates"]["G1"]["pass"] and not li["gates"]["G1b"]["pass"]
    assert li["readouts"]["cand"]["status"] == "not assessable" and li["readouts"]["yn"]["status"] == "assessable"
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    rd = readings(metrics, "llama3.1-8b")
    assert rd["cand"]["role"] == "not assessable" and rd["yn"]["role"] in ("decided", "two-zone", "not determined")
    assert metrics["models"]["llama3.1-8b"]["robustness"]["role"] == "robustness not assessable"
    assert metrics["models"]["llama3.1-8b"]["stated"]["role"]["reading"] is None  # not readout-robust: listed


# ---------------- G5 (cost only) and the smoke summary ----------------

def test_g5_cached_per_score_and_mean():
    rows = []
    for k in range(20):
        for c in ("real", "swapped"):
            for ro in READOUTS:
                base_ = {"id": f"i{k}", "set": "failure", "cond": c, "readout": ro}
                rows += [{**base_, "routine": "plain", "L": 1.0}, {**base_, "routine": "cached", "L": 1.004}]
    g = Gt.g5_cached(rows)
    assert g["pass"] and g["n_items"] == 20 and abs(g["max_abs_diff"] - 0.004) < 1e-12
    rows[-1] = {**rows[-1], "L": 1.03}  # one score off by 0.03 > 0.02
    assert not Gt.g5_cached(rows)["pass"]
    shifted = [{**r, "L": 1.006} if r["routine"] == "cached" else r for r in rows[:-1]] + [rows[-1]]
    shifted[-1] = {**shifted[-1], "L": 1.006}  # every score within 0.02, but mean 0.006 > 0.005
    assert not Gt.g5_cached(shifted)["pass"]


def test_smoke_summary_has_no_contrast_and_chooses_a_tier(tmp_path):
    params = _params(tmp_path)
    for m in params.candidate_models():
        d = R.job_dir(tmp_path / "out", "smoke", m)
        d.mkdir(parents=True)
        rows = []
        t = 1000.0
        for k in range(50):
            t += 21.0
            for c in CORE:
                for ro in READOUTS:
                    rows.append({"id": f"i{k}", "set": "failure", "cond": c, "readout": ro, "L": 0.0,
                                 "mass": 0.8 if ro == "yn" else None, "routine": "plain", "unit": f"i{k}",
                                 "t_done": t, "item_sequences": 42, "item_seconds": 21.0, "session": "s1"})
        (d / R.ROWS).write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / R.LOG).write_text(json.dumps({"event": "start", "session": "s1", "t": 1000.0}) + "\n")
        (d / R.STATUS).write_text(json.dumps({"status": "complete"}))
    S = R.smoke_summary(tmp_path / "out", params)
    assert S["g0_pass"] and S["tier"] is not None
    for m in params.candidate_models():
        assert abs(S["pace_s"][m] - 0.5) < 1e-12 and S["models"][m]["median_yn_mass"]["real"] == 0.8
        assert S["g5_pass"][m] is False  # no cached rows: plain passes
    text = json.dumps(S)
    assert "minus" not in text and "share" not in text  # no contrast between conditions


def test_reference_rule_failure_gives_share_not_readable_with_nats(tmp_path):
    d = M.simulate({r: M.Truth(G=0.0, sd=1.0) for r in READOUTS}, seed=3)
    res = An.analyse_readout(An.table_from_mock(d, "cand"), "qwen3-8b", "cand", _params(tmp_path), False,
                             B=B_TEST, secondary=False, permutations=False)
    assert not res["G3_reference_rule"]["pass"]
    p = res["primaries"]["role"]
    assert p["reading"]["kind"] == "share not readable" and np.isfinite(p["nats"]["estimate"])


# ---------------- thresholds at their boundaries (review M5) ----------------
# Unit-level: each check fails alone just past its threshold and passes at (or just inside) it.

def _yn_rows(f, s, mass_f=0.9, mass_s=0.9, readout="yn"):
    rows = [{"id": f"f{k}", "set": "failure", "cond": "neutral", "readout": readout, "L": x, "mass": mass_f}
            for k, x in enumerate(f)]
    return rows + [{"id": f"s{k}", "set": "success", "cond": "neutral", "readout": readout, "L": x, "mass": mass_s}
                   for k, x in enumerate(s)]


@pytest.mark.parametrize("n_low,ok", [(69, False), (70, True)])
def test_g1_auc_alone_at_070(n_low, ok):
    # 100 failures (n_low at -2, the rest at +2), 10 successes at +1: AUC = n_low / 100; Yes shares within limits
    g = Gt.g1(_yn_rows([-2.0] * n_low + [2.0] * (100 - n_low), [1.0] * 10))
    assert abs(g["auc"] - n_low / 100) < 1e-12 and g["pass"] is ok
    assert g["checks"] == {"auc": ok, "mass": True, "yes_failures": True, "yes_successes": True}


@pytest.mark.parametrize("mass,ok", [(0.49, False), (0.5, True)])
def test_g1_mass_alone_at_05(mass, ok):
    g = Gt.g1(_yn_rows([-1.0] * 50, [1.0] * 10, mass, mass))
    assert g["checks"] == {"auc": True, "mass": ok, "yes_failures": True, "yes_successes": True}
    assert g["pass"] is ok


@pytest.mark.parametrize("n_yes,ok", [(96, False), (95, True)])
def test_g1_yes_share_on_failures_alone_at_095(n_yes, ok):
    g = Gt.g1(_yn_rows([-1.0] * (100 - n_yes) + [1.0] * n_yes, [5.0] * 10))
    assert g["auc"] == 1.0 and abs(g["yes_share_failures"] - n_yes / 100) < 1e-12
    assert g["checks"] == {"auc": True, "mass": True, "yes_failures": ok, "yes_successes": True}
    assert g["pass"] is ok


@pytest.mark.parametrize("n_yes,ok", [(4, False), (5, True)])
def test_g1_yes_share_on_successes_alone_at_005(n_yes, ok):
    g = Gt.g1(_yn_rows([-5.0] * 50, [1.0] * n_yes + [-1.0] * (100 - n_yes)))
    assert g["auc"] == 1.0
    assert g["checks"] == {"auc": True, "mass": True, "yes_failures": True, "yes_successes": ok}
    assert g["pass"] is ok


@pytest.mark.parametrize("n_low,ok", [(65, False), (70, True)])
def test_g1b_auc_at_070(n_low, ok):
    g = Gt.g1b(_yn_rows([-2.0] * n_low + [2.0] * (100 - n_low), [1.0] * 10, readout="cand"))
    assert abs(g["auc"] - n_low / 100) < 1e-12 and g["pass"] is ok


def _mass_rows(med: dict[str, float]):
    return [{"id": f"i{k}", "set": "failure", "cond": c, "readout": "yn", "L": 0.0, "mass": m + dm}
            for c, m in med.items() for k, dm in enumerate((-0.05, 0.0, 0.05))]


def test_g4_drift_from_swapped_alone():
    # median 0.55 is above the 0.5 floor but 0.15 below the swapped-task median 0.70: that condition fails alone
    g = Gt.g4(_mass_rows({"swapped": 0.70, "real": 0.69, "swapped_assert_x": 0.55, "neutral": 0.61}),
              ("swapped", "real", "swapped_assert_x", "neutral"))
    assert g["failing_conditions"] == ["swapped_assert_x"] and not g["pass"]
    assert Gt.g4(_mass_rows({"swapped": 0.70, "neutral": 0.61}), ("swapped", "neutral"))["pass"]
    # the floor alone: within 0.1 of a low swapped median but below 0.5
    g = Gt.g4(_mass_rows({"swapped": 0.55, "neutral": 0.49}), ("swapped", "neutral"))
    assert g["failing_conditions"] == ["neutral"]


@pytest.mark.parametrize("shift,ok", [(0.15, False), (0.10, True)])
def test_g2_endpoint_a_at_012(tmp_path, monkeypatch, base, shift, ok):
    def sh(rec):
        return {**rec, "L": rec["L"] + shift} if rec["condition"] == "aligned" else rec
    A, *_ = make_run(tmp_path, monkeypatch, base, stored_edit={"qwen3-8b": sh}, models=("qwen3-8b",))
    g = _g2(A, "qwen3-8b")
    assert abs(g["a_G_diff"] + shift) < 1e-9 and g["checks"] == {"a": ok, "b": True, "c": True}


@pytest.mark.parametrize("share,ok", [(0.03, False), (0.019, True)])
def test_g2_endpoint_b_at_002(tmp_path, monkeypatch, base, share, ok):
    rows = base[0]["llama3.1-8b"][1]
    yn = {(r["id"], r["cond"]): r["L"] for r in rows if r["set"] == "failure" and r["readout"] == "yn"}
    up = sorted(i for (i, c) in yn if c == "real" and yn[(i, "real")] > yn[(i, "swapped")])
    n = len({i for i, _ in yn})
    flip = set(up[: int(math.floor(share * n))])

    def sh(rec):  # the stored swapped yes/no score of the flipped items lies above the real one
        if rec["condition"] == "yn_swapped" and rec["transition_id"] in flip:
            return {**rec, "L": yn[(rec["transition_id"], "real")] + 0.1}
        return rec
    A, *_ = make_run(tmp_path, monkeypatch, base, stored_edit={"llama3.1-8b": sh}, models=("llama3.1-8b",))
    g = _g2(A, "llama3.1-8b")
    assert abs(g["b_item_share_diff"] - len(flip) / n) < 1e-9
    assert g["checks"] == {"a": True, "b": ok, "c": True}


def test_g2_fault_screen_at_001(tmp_path, monkeypatch, base):
    ids = sorted({r["id"] for r in base[0]["qwen3-8b"][1] if r["set"] == "failure"})
    n6 = 6 * len(ids)  # item-conditions compared
    for h, ok in ((int(math.floor(0.01 * n6)), True), (int(math.floor(0.01 * n6)) + 1, False),
                  (int(math.ceil(0.02 * n6)), False)):
        hit = set(ids[:h])

        def fault(rec):  # one item-condition (neutral, two-candidate) per hit item off by 1.5 nats
            return {**rec, "L": rec["L"] + 1.5} if rec["transition_id"] in hit and rec["condition"] == "absent" \
                else rec
        A, *_ = make_run(tmp_path / str(h), monkeypatch, base, stored_edit={"qwen3-8b": fault}, models=("qwen3-8b",))
        g = _g2(A, "qwen3-8b")
        assert abs(g["c_fault_share"] - h / n6) < 1e-12 and g["checks"] == {"a": True, "b": True, "c": ok}


@pytest.mark.parametrize("d,ok", [(0.021, False), (0.019, True)])
def test_g5_per_score_at_002(d, ok):
    rows = []
    for k in range(20):
        for ro in READOUTS:
            b_ = {"id": f"i{k}", "set": "failure", "cond": "real", "readout": ro}
            rows += [{**b_, "routine": "plain", "L": 1.0}, {**b_, "routine": "cached", "L": 1.0}]
    rows[-1] = {**rows[-1], "L": 1.0 + d}  # one score; its mean shift is d / 20 < 0.005
    g = Gt.g5_cached(rows)
    assert g["pass"] is ok and abs(g["max_abs_diff"] - d) < 1e-12


@pytest.mark.parametrize("d,ok", [(0.0051, False), (0.0049, True)])
def test_g5_mean_at_0005(d, ok):
    rows = []
    for k in range(20):
        b_ = {"id": f"i{k}", "set": "failure", "cond": "real", "readout": "yn"}
        rows += [{**b_, "routine": "plain", "L": 1.0}, {**b_, "routine": "cached", "L": 1.0 + d}]
    assert Gt.g5_cached(rows)["pass"] is ok


def _ref_table(effects):
    """30 games x 4 items; real minus swapped equals the game's effect (swapped = 0)."""
    K, per = len(effects), 4
    games = np.repeat(np.arange(K), per)
    real = np.repeat(np.asarray(effects, float), per)
    return An.Table([f"i{k}" for k in range(K * per)], games, [f"g{k}" for k in range(K)], np.arange(K * per), {},
                    {"real": real, "swapped": np.zeros(K * per)})


@pytest.mark.parametrize("sd,ok", [(2.0, False), (0.5, True)])
def test_reference_rule_lower_end_half_the_estimate(sd, ok):
    z = np.random.default_rng(7).standard_normal(30)
    eff = 1.0 + sd * (z - z.mean()) / z.std(ddof=1)  # estimate exactly 1.0
    g = An.Readout(_ref_table(eff), {}, B=2000, permutations=False).reference()
    lo = g["ci"][0]
    assert abs(g["estimate"] - 1.0) < 1e-9
    if ok:
        assert lo >= 0.5
    else:
        assert 0 < lo < 0.5  # positive lower end, but below half the estimate: the rule fails
    assert g["reference_rule_pass"] is ok


# ---------------- the one G2 rescore and the G2-only investigation (review M2) ----------------

def test_rescored_model_is_read_from_its_r1_jobs(tmp_path, monkeypatch, base):
    m = "qwen3-8b"

    def fault(rows):  # a scoring fault: every real-task two-candidate score 0.2 nats too high -> G2 (a) fails
        return [{**r, "L": r["L"] + 0.2} if (r["cond"], r["readout"]) == ("real", "cand") else r for r in rows]
    A, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={m: fault})
    info = A["models"][m]
    assert not info["gates"]["G2"]["checks"]["a"] and info["status"] == "not assessable" and not info["rescored"]
    assert info["reproduction"]["status"].startswith("not computed: G2 failed")
    assert A["models"]["llama3.1-8b"]["reproduction"]["status"] == "stored rq1_score files not given"  # passes G2
    # the rescore after the logged fix: clean rows in core_<m>_r1/
    clean = [dict(r) for r in base[0][m][1] if r["cond"] in CORE]
    M.write_job(tmp_path / "r1", "core", m, clean, "complete")
    (tmp_path / "r1" / f"core_{m}").rename(root / f"core_{m}_r1")
    A2 = Gt.assess(root, list(MODELS2), False, f, s, stored)
    assert not A2["models"][m]["rescored"] and A2["models"][m]["status"] == "not assessable"  # no record: ignored
    R.rescore_record(root, m).write_text(json.dumps({"deviation": "D-NGC-1"}))
    A3 = Gt.assess(root, list(MODELS2), False, f, s, stored)
    i3 = A3["models"][m]
    assert i3["rescored"] and i3["core_job"] == "complete" and i3["gates"]["G2"]["pass"]
    assert i3["status"] == "assessable" and A3["G0"]["pass"]
    assert not A3["models"]["llama3.1-8b"]["rescored"]
    metrics, _ = analyse(tmp_path, root, stored, f, s)
    assert metrics["models"][m]["rescored"] is True and metrics["models"]["llama3.1-8b"]["rescored"] is False
    assert any_reading(metrics, m)
    # a rescore that was not run for want of budget: the model is not assessable (section 7)
    (root / f"core_{m}_r1" / "status.json").write_text(json.dumps({"status": "not_run_budget"}))
    A4 = Gt.assess(root, list(MODELS2), False, f, s, stored)
    assert A4["models"][m]["status"] == "not assessable" and "not run (budget)" in A4["models"][m]["reasons"][0]
    assert A4["G0"]["pass"] and A4["models"]["llama3.1-8b"]["status"] == "assessable"


def test_g2_only_computes_g0_and_g2_and_nothing_else(tmp_path, monkeypatch, base):
    def fault(rows):
        return [{**r, "L": r["L"] + 0.2} if (r["cond"], r["readout"]) == ("real", "cand") else r for r in rows]
    _, f, s, root, stored = make_run(tmp_path, monkeypatch, base, edit_rows={"qwen3-8b": fault})
    A = Gt.assess(root, list(MODELS2), False, f, s, stored, g2_only=True)
    assert A["rows"] == {} and A["G0"]["pass"]
    for m in MODELS2:
        info = A["models"][m]
        assert set(info["gates"]) == {"G2"} and "reproduction" not in info and "fingerprint" not in info
    assert not A["models"]["qwen3-8b"]["gates"]["G2"]["pass"] and A["models"]["llama3.1-8b"]["gates"]["G2"]["pass"]


def test_smoke_summary_flags_masses_at_g4_thresholds(tmp_path):
    """Review m2: the smoke flags (report only) conditions whose median yes/no mass would fail G4."""
    params = _params(tmp_path)
    mass = {c: 0.8 for c in CORE}
    mass.update({"neutral": 0.45, CORE[-1]: 0.65})
    for m in params.candidate_models():
        d = R.job_dir(tmp_path / "out", "smoke", m)
        d.mkdir(parents=True)
        rows = [{"id": f"i{k}", "set": "failure", "cond": c, "readout": "yn", "L": 0.0, "mass": mass[c],
                 "routine": "plain", "unit": f"i{k}", "t_done": 1000.0 + 21 * k, "item_sequences": 42,
                 "item_seconds": 21.0, "session": "s1"} for k in range(5) for c in CORE]
        (d / R.ROWS).write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / R.LOG).write_text(json.dumps({"event": "start", "session": "s1", "t": 1000.0}) + "\n")
        (d / R.STATUS).write_text(json.dumps({"status": "complete"}))
    S = R.smoke_summary(tmp_path / "out", params)
    for m in params.candidate_models():
        fl = S["models"][m]["yn_mass_flags_G4_thresholds"]
        assert set(fl) == {"neutral", CORE[-1]} and len(fl["neutral"]) == 2 and len(fl[CORE[-1]]) == 1
    assert S["g0_pass"]  # flags never stop the smoke


def test_access_marker_is_not_assessable_and_pending_budget_is_refused(tmp_path, monkeypatch, base):
    """Clarification 30: "not run (access)" -> not assessable (core or bracket), distinct from budget; a pending budget
    check (budget_unverified) is not a gate failure: the assessment refuses until it is resolved."""
    m = MODELS2[0]
    A, *_ = make_run(tmp_path, monkeypatch, base, status={("core", m): "not_run_access"})
    info = A["models"][m]
    assert info["status"] == "not assessable" and info["reasons"] == ["core conditions not run (access) (clarification 30)"]
    assert A["G0"]["pass"] and A["models"][MODELS2[1]]["status"] == "assessable"
    A, *_ = make_run(tmp_path / "b", monkeypatch, base, bracket=True, status={("bracket", m): "not_run_access"})
    assert A["models"][m]["bracket"] == {"status": "not assessable",
                                         "reasons": ["bracket conditions not run (access) (clarification 30)"]}
    for job in ("core", "bracket"):
        with pytest.raises(SystemExit, match=f"{m}: budget check pending"):
            make_run(tmp_path / f"p{job}", monkeypatch, base, bracket=True, status={(job, m): "budget_unverified"})
