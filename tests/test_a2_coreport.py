"""A2 co-report (deviation D-A2-2): every scale, contrast, split and completeness check on synthetic runs with known
values. CPU only, no torch."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))
pytest.importorskip("scipy")
import A2_coreport as C  # noqa: E402

N_F, N_S = 1500, 292


def _items(root: Path) -> None:
    d = root / "items"
    d.mkdir(parents=True)
    fails = []
    for k in range(N_F):
        named = k < 300
        hist = [("go to shelf 1", "On the shelf 1, you see a mug 2." if named else "On the shelf 1, you see a cup 1.")]
        fails.append({"id": f"f{k}", "goal_object": "mug", "history_pairs": hist,
                      "determination_reason": "not_holding_object" if k % 2 else "away_from_receptacle",
                      "candidates": {"o_plus": "You put the mug 1 in/on the shelf 1."}})
    succ = [{"id": f"s{k}", "goal_object": "mug", "history_pairs": [],
             "candidates": {"o_plus": "You pick up the mug 1." if k < 236 else "On the shelf 1, you see nothing."}}
            for k in range(N_S)]
    (d / "items_fail.jsonl").write_text("".join(json.dumps(x) + "\n" for x in fails))
    (d / "items_succ.jsonl").write_text("".join(json.dumps(x) + "\n" for x in succ))


def _run(root: Path, name: str, eff_named: float, eff_unnamed: float, fail_neutral: float = -10.0,
         succ_neutral: float = 6.0, competent: bool = True, drop: int = 0) -> None:
    d = root / "runs" / name
    (d / "eval").mkdir(parents=True)
    recs = []
    for k in range(N_F - drop):
        e = eff_named if k < 300 else eff_unnamed
        for cond, L in (("aligned", fail_neutral + e), ("swapped", fail_neutral), ("neutral", fail_neutral)):
            recs.append({"set": "fail", "id": f"f{k}", "cond": cond, "tag": None, "cand": "plus",
                         "lp_first": L - 1.0, "lp_nothing": -1.0})
    for k in range(N_S):
        for cond in ("aligned", "swapped", "neutral"):
            recs.append({"set": "succ", "id": f"s{k}", "cond": cond, "tag": None, "cand": "plus",
                         "lp_first": succ_neutral - 1.0, "lp_nothing": -1.0})
    (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "competence.json").write_text(json.dumps({"pass": competent}))


@pytest.fixture()
def tree(tmp_path):
    _items(tmp_path)
    _run(tmp_path, "base", 0.1, 0.1, fail_neutral=-1.0, succ_neutral=0.0)
    for s, jitter in ((1, 0.0), (2, 0.2), (3, -0.2)):
        _run(tmp_path, f"P_s{s}", 3.0 + jitter, 3.0 + jitter)
        _run(tmp_path, f"S_s{s}", 2.0 + jitter, 2.0 + jitter)
        _run(tmp_path, f"R_s{s}", 0.2 + jitter / 10, 1.0 + jitter / 10)
    return tmp_path


def test_scales_contrasts_and_split(tree):
    r = C.coreport(tree / "runs", tree / "items", C.parse_plan("base,S:1-3,P:1-3,R:1-3"))
    assert r["missing_or_incomplete"] == [] and r["not_competent"] == []
    b = r["backbone"]
    assert b["nats"] == pytest.approx(0.1) and b["flip_rate"] == 0.0
    assert b["neutral_gap"] == pytest.approx(1.0) and b["effect_over_gap"] == pytest.approx(0.1)
    assert b["n_succ_you"] == 236
    p = r["arms"]["P"]
    assert p["nats"]["mean"] == pytest.approx(3.0)
    want = sum(C.sig(-10.0 + 3.0 + j) - C.sig(-10.0) for j in (0.0, 0.2, -0.2)) / 3
    assert p["prob_shift"]["mean"] == pytest.approx(want, rel=1e-6)
    assert p["effect_over_gap"]["mean"] == pytest.approx(3.0 / 16.0)
    # R: 300 named items at 0.2, 1,200 unnamed at 1.0 -> mean 0.84
    assert r["arms"]["R"]["nats"]["mean"] == pytest.approx(0.84)
    c = r["contrasts"]["nats"]
    assert c["R-P_paired_by_seed"]["diff"] == pytest.approx(0.84 - 3.0)
    assert c["R-S_welch"]["diff"] == pytest.approx(0.84 - 2.0)
    assert c["R/P_ratio_of_means"] == pytest.approx(0.84 / 3.0)
    assert c["R/P_paired_log_ratio"]["ratio"] == pytest.approx(math.exp(sum(
        math.log((0.84 + j / 10 * 1.0) / (3.0 + j)) for j in (0.0, 0.2, -0.2)) / 3), rel=1e-6)
    ns = r["arms"]["R"]["named_split"]["not_holding_object"]
    assert ns["named_nats"] == pytest.approx(0.2) and ns["unnamed_nats"] == pytest.approx(1.0)
    assert ns["n_named"] == 150 and ns["n_unnamed"] == 600
    assert r["arms"]["S"]["named_split"]["away_from_receptacle"]["unnamed_over_named"] == pytest.approx(1.0)
    # flips: none of these runs crosses zero under either task line
    assert r["arms"]["P"]["flip_rate"]["mean"] == 0.0


def test_flip_rate_counts_decision_changes(tmp_path):
    _items(tmp_path)
    _run(tmp_path, "base", 0.0, 0.0)
    _run(tmp_path, "P_s1", 12.0, 12.0)  # aligned at +2 > 0, swapped at -10: every item flips
    r = C.coreport(tmp_path / "runs", tmp_path / "items", ["base", "P_s1"])
    assert r["per_run"]["P_s1"]["flip_rate"] == 1.0


def test_missing_incomplete_and_incompetent_runs_are_listed(tree):
    import shutil

    shutil.rmtree(tree / "runs" / "R_s3")
    shutil.rmtree(tree / "runs" / "S_s2")
    _run(tree, "S_s2", 2.0, 2.0, drop=5)
    (tree / "runs" / "P_s2" / "competence.json").write_text(json.dumps({"pass": False}))
    r = C.coreport(tree / "runs", tree / "items", C.parse_plan("base,S:1-3,P:1-3,R:1-3"))
    assert r["status"]["R_s3"] == "missing"
    assert r["status"]["S_s2"].startswith("incomplete")
    assert r["missing_or_incomplete"] == ["R_s3", "S_s2"]
    assert r["not_competent"] == ["P_s2"]
    assert sorted(r["arms"]["P"]["nats"]["per_seed"]) == [1, 3]  # the incompetent run is left out
    r2 = C.coreport(tree / "runs", tree / "items", C.parse_plan("base,S:1-3,P:1-3,R:1-3"), all_runs=True)
    assert sorted(r2["arms"]["P"]["nats"]["per_seed"]) == [1, 2, 3]


def test_named_in_history_matches_whole_words():
    t = {"goal_object": "mug", "history_pairs": [("look", "You see a mugshot 1 and a cup 1.")]}
    assert not C.named_in_history(t)
    t["history_pairs"] = [("look", "You see a mug 1.")]
    assert C.named_in_history(t)


def test_parse_plan():
    assert C.parse_plan("base,S:1-2,R:4") == ["base", "S_s1", "S_s2", "R_s4"]
