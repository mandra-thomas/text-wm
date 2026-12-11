"""Synthetic study: scorer plumbing (mock), the pilot gate, the main analysis on planted effects, and every branch of
the account reading (notes/research/synthetic_tsys_design.md sections 3 and 8). CPU only; no model."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.syn import analysis as A
from wf.research.syn import gate as G
from wf.research.syn import items as I
from wf.research.syn import score as S
from wf.research.syn import simulate as SIM

B_TEST = 800


@pytest.fixture(scope="module")
def main_items():
    return I.build(I.specs("main", 120, 80), "test")


@pytest.fixture(scope="module")
def pilot_items():
    return I.build(I.specs("competence", 45), "pilot")


def _run(tmp, items, truths: dict, version="main", b=B_TEST):
    data = {}
    for k, tr in truths.items():
        SIM.write_scores(tmp, version, k, items, tr, seed=hash(k) % 1000)
        v, ms, _ = A.load_scores(tmp, version, k)
        data[k] = (v, ms)
    return data if version == "competence" else A.analyse(items, data, b=b)


# ---------------------------------------------------------------- reading branches (design 3.7)

def test_every_reading_branch():
    st = lambda **kw: {a: kw.get(a, "contradicted") for a in A.ACCOUNTS}
    assert A.reading(st(lexical="consistent")) == "sole account: lexical"
    assert A.reading(st(plausibility="consistent", budget="consistent")) == "jointly consistent: plausibility + budget"
    assert A.reading(st(budget="consistent", uncertainty="consistent")).startswith("not separated")
    assert A.reading(st(plausibility="consistent", budget="untested")) == \
        "consistent with plausibility; not excluded: budget"
    assert A.reading(st()) == "no single account"
    assert A.reading(st(budget="untested", uncertainty="untested")) == "undecided: budget, uncertainty"


def test_account_status_uses_determined_labels_only():
    labs = {"F": "below", "D": "above", "Db": "above", "N": "equal", "U": "equal", "Dd": "equal"}
    s = A.account_status(labs)
    assert s["plausibility"] == "consistent" and s["budget"] == "consistent"
    assert s["lexical"] == s["semantic"] == s["distortion"] == s["uncertainty"] == "contradicted"
    s = A.account_status({"F": "untested", "D": "above", "Db": "untested"})
    assert s["plausibility"] == "untested" and s["budget"] == "untested" and s["uncertainty"] == "untested"
    assert s["lexical"] == "contradicted"          # D above contradicts its "equal"


def test_holm_and_equivalence_first():
    n = 2001
    x = np.r_[1.1, np.random.default_rng(0).normal(1.1, 0.03, n - 1)]
    c = A.label_ratio(x, np.ones(n), 1.0)
    lab = A.assign_labels({"F": c})["F"]["label"]
    assert lab == "equal"                           # within 0.25 of 1, read first though also "above"
    x = np.r_[1.6, np.random.default_rng(1).normal(1.6, 0.05, n - 1)]
    assert A.assign_labels({"D": A.label_ratio(x, np.ones(n), 1.0)})["D"]["label"] == "above"
    x = np.r_[1.0, np.random.default_rng(2).normal(1.0, 0.6, n - 1)]
    assert A.assign_labels({"D": A.label_ratio(x, np.ones(n), 1.0)})["D"]["label"] == "not determined"
    den = np.r_[0.5, np.random.default_rng(3).normal(0.05, 0.1, n - 1)]
    assert A.assign_labels({"D": A.label_ratio(np.ones(n), den, 1.0)})["D"]["label"].startswith(
        "not determined (unstable")
    assert A.holm({"a": 0.01, "b": 0.02, "c": 0.04}) == {"a": 0.03, "b": 0.04, "c": 0.04}


# ---------------------------------------------------------------- planted effects, end to end through analyse

def test_planted_plausibility_and_budget(tmp_path, main_items):
    tr = {"family": {"familiar": 1.0, "arbitrary": 0.5, "counter": 1.0}, "depth": {"D0": 1.0, "D2": 1.6}}
    met = _run(tmp_path, main_items, {"qwen3-8b": tr, "olmo2-7b-instruct": tr})
    assert met["c1_gate"]["label"] == "positive"
    lab = {k: v["label"] for k, v in {**met["design_family"], **met["replication_family"]}.items()}
    assert lab["F"] == "below" and lab["D"] == "above" and lab["Db"] == "above"
    assert abs(met["design_family"]["F"]["summary"]["est"] - 0.5) < 0.06
    assert abs(met["design_family"]["D"]["summary"]["est"] - 1.6) < 0.12
    assert lab["N"] == "equal" and lab["U"] == "equal" and lab["Dd"] == "equal"
    assert met["reading"] == "jointly consistent: plausibility + budget"


def test_planted_lexical_only(tmp_path, main_items):
    met = _run(tmp_path, main_items, {"qwen3-8b": {}, "llama3.1-8b": {}})
    assert met["reading"] == "sole account: lexical"


def test_planted_semantic_and_distortion_mixture(tmp_path, main_items):
    tr = {"naming": {"household": 1.0, "madeup": 0.5, "shape": 1.0}, "U": 0.0, "desire": 1.0}
    met = _run(tmp_path, main_items, {"qwen3-8b": tr, "olmo2-7b-instruct": tr})
    lab = {k: v["label"] for k, v in met["replication_family"].items()}
    assert lab["N"] == "below" and lab["U"] == "below" and lab["Dd"] == "above"
    assert met["reading"] == "no single account"


def test_planted_uncertainty_signature(tmp_path, main_items):
    """The goal effect depends only on the model's uncertainty, and D2 failures are less certain: D reads above, D|b
    does not read above (the depth growth is a confidence effect)."""
    tr = {"uncertainty_slope": 0.6, "competence": {"familiar|D2": 0.35, "arbitrary|D2": 0.35, "counter|D2": 0.35},
          "c": 4.0}
    met = _run(tmp_path, main_items, {"qwen3-8b": tr, "olmo2-7b-instruct": tr})
    assert met["c1_gate"]["label"] == "positive"
    assert met["design_family"]["D"]["label"] == "above"
    assert met["design_family"]["Db"]["label"] != "above"
    assert met["accounts"]["budget"] in ("contradicted", "untested")


def test_planted_no_goal_effect(tmp_path, main_items):
    met = _run(tmp_path, main_items, {"qwen3-8b": {"delta": 0.0}, "llama3.1-8b": {"delta": 0.0}})
    assert met["c1_gate"]["label"] == "about zero"
    assert met["outcome"] == "no goal effect on determined failures in these worlds"
    assert all(v["label"].startswith("not read") for v in met["design_family"].values())


def test_empty_claim_set_when_arbitrary_rules_are_not_followed(tmp_path, main_items):
    tr = {"competence": {"arbitrary|D0": 0.0, "arbitrary|D2": 0.0}}
    met = _run(tmp_path, main_items, {"qwen3-8b": tr, "olmo2-7b-instruct": tr})
    assert met["claim_sets"]["family_and_depth"] == []
    assert met["outcome"].startswith("not determined (no core model")
    assert all(v["label"].startswith("untested") for v in met["design_family"].values())


def test_policy_coherence_is_recovered(tmp_path, main_items):
    met = _run(tmp_path, main_items, {"qwen3-8b": {"coherence": 0.8}, "llama3.1-8b": {}})
    q = met["exploratory"]["policy"]["qwen3-8b"]["coherence_interaction_X_minus_Z"]
    l_ = met["exploratory"]["policy"]["llama3.1-8b"]["coherence_interaction_X_minus_Z"]
    assert q["ci95"][0] > 0 and l_["ci95"][0] < 0 < l_["ci95"][1]


def test_per_model_dominance_flag(tmp_path, main_items):
    met = _run(tmp_path, main_items, {"qwen3-8b": {"delta": 4.0, "item_sd": 0.5},
                                      "olmo2-7b-instruct": {"delta": 0.3}})
    assert met["c1_gate"]["label"] == "positive"
    # on the common scale each model is standardized by its own SD, so neither dominates F's denominator by size alone
    assert set(met["design_family"]["F"]["per_model"]) == {"qwen3-8b", "olmo2-7b-instruct"}


# ---------------------------------------------------------------- pilot gate

def test_pilot_gate_viability(tmp_path, pilot_items):
    data = _run(tmp_path, pilot_items, {"qwen3-8b": {}, "olmo2-7b-instruct": {},
                                        "llama3.1-8b": {"competence": {"arbitrary|D2": 0.0}},
                                        "mistral-7b-v0.3": {"proximity": True}}, version="competence")
    g = A.pilot_gate(pilot_items, data)
    pm = g["per_model"]
    assert pm["qwen3-8b"]["passes_all_four_primary_cells"] and pm["olmo2-7b-instruct"]["passes_all_four_primary_cells"]
    assert not pm["llama3.1-8b"]["passes_all_four_primary_cells"]
    assert pm["llama3.1-8b"]["cells"]["arbitrary|D2"]["reason"].startswith("AUC below")
    # a proximity binder fails on the adversarial pairs
    assert not pm["mistral-7b-v0.3"]["passes_all_four_primary_cells"]
    assert any("adversarial" in pm["mistral-7b-v0.3"]["cells"][f"{f}|{c}"]["reason"] for f, c in A.PRIMARY_CELLS)
    assert g["viable"] and g["models_passing_all_four_primary_cells"] == ["qwen3-8b", "olmo2-7b-instruct"]
    data.pop("olmo2-7b-instruct")
    assert not A.pilot_gate(pilot_items, data)["viable"]


def test_gate_and_analysis_entry_points(tmp_path, pilot_items, monkeypatch):
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    small_main = I.build(I.specs("main", 30, 20), "test")
    d = tmp_path / "items"
    d.mkdir()
    shas = {}
    for v, its in (("competence", pilot_items), ("main", small_main)):
        blob = "".join(json.dumps(t, sort_keys=True) + "\n" for t in its).encode()
        (d / f"items_{v}.jsonl").write_bytes(blob)
        shas[v] = hashlib.sha256(blob).hexdigest()
    models = ["qwen3-8b", "olmo2-7b-instruct"]
    for k in models:
        SIM.write_scores(tmp_path, "competence", k, pilot_items, {}, commit="C0", items_sha=shas["competence"])
    args = ["--root", str(tmp_path), "--items", str(d / "items_competence.jsonl"), "--items-sha", shas["competence"],
            "--main-items", str(d / "items_main.jsonl"), "--main-items-sha", shas["main"], "--models", ":".join(models),
            "--tag-commit", "C0", "--out", str(tmp_path / "gates" / "gate.json")]
    assert G.main(args) == 0
    g = json.loads((tmp_path / "gates" / "gate.json").read_text())
    assert g["pass"] is True and g["infrastructure_ok"] and (tmp_path / "gates" / "pilot_report.md").exists()
    c = g["release_cost"]["main"]
    assert c["ok"] and c["reservation_gpu_hours"] >= c["projected_gpu_hours"] > 0
    assert all(v["time_limit_minutes"] % 5 == 0 for v in c["per_model"].values())
    assert "gate.json" in (tmp_path / "gates" / "SHA256SUMS").read_text()
    # a wrong commit fails the infrastructure check
    assert G.main(args[:-4] + ["--tag-commit", "OTHER", "--out", str(tmp_path / "gates" / "g2.json")]) == 0
    assert json.loads((tmp_path / "gates" / "g2.json").read_text())["pass"] is False
    # analysis before main scores exist: a report that says so
    out = tmp_path / "analysis"
    a = ["--root", str(tmp_path), "--items", str(d / "items_main.jsonl"), "--items-sha", shas["main"],
         "--models", ":".join(models), "--out", str(out), "--pilot-gate", str(tmp_path / "gates" / "gate.json"),
         "--draws", "300"]
    assert A.main(a) == 0
    assert "No main-run scores" in (out / "report.md").read_text()
    for k in models:
        SIM.write_scores(tmp_path, "main", k, small_main, {}, commit="C0", items_sha=shas["main"])
    assert A.main(a) == 0
    rep = (out / "report.md").read_text()
    assert "Reading" in rep and "Confirmatory design family" in rep
    met = json.loads((out / "metrics.json").read_text())
    assert met["completeness"]["qwen3-8b"]["complete"]
    sums = (out / "SHA256SUMS").read_text()
    assert "metrics.json" in sums and "report.md" in sums


# ---------------------------------------------------------------- scorer (mock model)

def test_scorer_mock_resume_and_refusal(tmp_path, pilot_items, monkeypatch):
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    blob = "".join(json.dumps(t, sort_keys=True) + "\n" for t in pilot_items).encode()
    p = tmp_path / "items.jsonl"
    p.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    args = ["--model", "qwen3-8b", "--version", "competence", "--items", str(p), "--items-sha", sha,
            "--out-root", str(tmp_path), "--limit", "3"]
    assert S.main(args) == 0
    sp = tmp_path / "smoke" / "qwen3-8b" / "scores.jsonl"
    rows = [json.loads(x) for x in sp.read_text().splitlines()]
    want = S.plan(S.limit_items(pilot_items, 3), "competence")
    assert {(r["transition_id"], r["condition"]) for r in rows} == {(t["id"], c) for t, c in want}
    n = len(rows)
    sp.write_text(sp.read_text() + '{"transition_id": "cut')        # a line cut by a killed job
    assert S.main(args) == 0
    assert len(sp.read_text().splitlines()) == n                     # resumed: nothing rescored, cut line dropped
    rows[0]["item_hash"] = "0" * 64
    sp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(SystemExit):
        S.main(args)
    with pytest.raises(SystemExit):
        S.main(args[:7] + ["0" * 64] + args[8:])                       # wrong items SHA-256


def test_conditions_round_trip_and_plan(main_items):
    for t, c in S.plan(main_items[:50], "main"):
        line, ro, ex = S.parse_cond(c)
        assert S.cond_name(line, ro, ex) == c and ro in ("R1", "R2") and ex in ("goal", "neutral")
    pol = next(t for t in main_items if t["block"] == "policy")
    assert [c for t, c in S.plan([pol], "main")] == ["R2|aligned|goal", "R2|swapped|goal", "R2|neutral|goal"]
