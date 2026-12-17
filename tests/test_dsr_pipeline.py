"""End-to-end mock pipeline tests for DS-R (`models.py`, `score.py`, `analysis.py`)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from wf.research.ds import analysis as AN
from wf.research.ds import items as IT
from wf.research.ds import models as MD
from wf.research.ds import score as SC


def _subset_items(tmp_path: Path, n_dev_games: int = 8, n_conf_games: int = 12) -> Path:
    """Build a small real-structure items subset with valid .sha256 sidecar."""
    rows = IT.read_items(IT.ITEMS_PATH)
    dev_g = sorted({r["game"] for r in rows if r["split"] == "dev"})[:n_dev_games]
    conf_g = sorted({r["game"] for r in rows if r["split"] == "confirmatory"})[:n_conf_games]
    keep = set(dev_g) | set(conf_g)
    sub = [r for r in rows if r["game"] in keep]
    # Keep at most 2 states per game for speed, ensuring >=2 smoke states
    counts: dict[str, int] = {}
    trimmed = []
    for r in sub:
        g = r["game"]
        counts[g] = counts.get(g, 0) + 1
        if counts[g] <= 2:
            r2 = dict(r)
            r2["smoke"] = g in set(dev_g[:3]) and counts[g] == 1
            trimmed.append(r2)
    p = tmp_path / "sub_items.jsonl.gz"
    IT.write_items(trimmed, p)
    return p


def test_roster_and_prefix_helper():
    assert set(MD.ROSTER) == {
        "qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b",
        "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it",
    }
    assert MD.common_prefix_len([[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 9]]) == 2
    assert MD.common_prefix_len([[1, 2], [1, 2]]) == 1  # leaves >=1 suffix token
    assert MD.round_grid(0.501) == 0.5


def test_score_resume_torn_line_and_wall_limit(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    items_p = _subset_items(tmp_path, n_dev_games=3, n_conf_games=3)
    out_dir = tmp_path / "runs"

    # 1. Partial run with max_states=3
    rc = SC.run_scoring(
        model_tag="qwen3-8b", items_path=items_p, out_dir=out_dir,
        partition="all", shard_idx=0, n_shards=1, max_states=3,
    )
    assert rc == 0
    scores_p = out_dir / "scores_qwen3-8b_shard00.jsonl"
    done_p = out_dir / "done_qwen3-8b_shard00.jsonl"
    n_done_first = len(SC._read_jsonl(done_p))
    assert n_done_first == 3

    # Append a torn line to scores JSONL and verify repair + full resume
    with open(scores_p, "ab") as f:
        f.write(b'{"key": "torn_line_without_brace')
    rc2 = SC.run_scoring(
        model_tag="qwen3-8b", items_path=items_p, out_dir=out_dir,
        partition="all", shard_idx=0, n_shards=1, max_states=0,
    )
    assert rc2 == 0
    all_rows = IT.read_items(items_p)
    assert len(SC._read_jsonl(done_p)) == len(all_rows)
    # Re-running is a strict no-op (zero duplicate score rows appended)
    n_scores_before = len(SC._read_jsonl(scores_p))
    rc3 = SC.run_scoring(
        model_tag="qwen3-8b", items_path=items_p, out_dir=out_dir,
        partition="all", shard_idx=0, n_shards=1, max_states=0,
    )
    assert rc3 == 0
    assert len(SC._read_jsonl(scores_p)) == n_scores_before

    # 2. Immediate wall-limit stop returns exit code 3
    out_wall = tmp_path / "runs_wall"
    rc_wall = SC.run_scoring(
        model_tag="qwen3-8b", items_path=items_p, out_dir=out_wall,
        partition="all", shard_idx=0, n_shards=1, stop_epoch=1.0,
    )
    assert rc_wall == 3


def test_end_to_end_analysis_gate_pass_and_sha256(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    items_p = _subset_items(tmp_path, n_dev_games=8, n_conf_games=12)
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "analysis"

    # Score in 2 shards to test multi-shard merging
    for sh in (0, 1):
        rc = SC.run_scoring(
            model_tag="llama3.1-8b", items_path=items_p, out_dir=runs_dir,
            partition="all", shard_idx=sh, n_shards=2,
        )
        assert rc == 0

    m = AN.analyse_model(
        model_tag="llama3.1-8b", items_path=items_p, runs_dir=runs_dir,
        out_dir=out_dir, boot_b=100,
    )
    assert m["gates"]["G0"]["ok"] is True
    assert m["gates"]["G1"]["ok"] is True
    assert m["gates"]["all_passed"] is True
    assert len(m["primary"]) == 4
    assert all(c["verdict"] != "not assessable (failed competence gate)" for c in m["primary"].values())
    ctrl = m["prediction_diagnostics"]["control_spillover_aware_minus_blind"]
    assert "nats_excess_over_bayesian_delta" in ctrl and "nats_raw" in ctrl
    assert "target_conflation_simple_p_aw_zero" in m["prediction_diagnostics"]
    assert "exact_reference_excess_shift_nats" in m["prediction_diagnostics"]
    assert m["boot_seed"] == 20261216

    # Verify SHA256SUMS matches metrics.json and report.md
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums) == 2
    for ln in sums:
        want, fname = ln.split()
        got = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert got == want


def test_failed_g1_gate_blocks_confirmatory_verdicts(tmp_path: Path, monkeypatch):
    """A model that fails G1 (blind worse than uniform) MUST be reported 'not assessable'."""
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    items_p = _subset_items(tmp_path, n_dev_games=8, n_conf_games=12)
    runs_dir = tmp_path / "runs_bad"
    out_dir = tmp_path / "analysis_bad"

    SC.run_scoring("olmo2-7b", items_p, runs_dir, partition="all")
    # Invert every score so blind performs worse than uniform
    sp = runs_dir / "scores_olmo2-7b_shard00.jsonl"
    rows = SC._read_jsonl(sp)
    for r in rows:
        r["L"] = -float(r["L"])
    with open(sp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    m = AN.analyse_model("olmo2-7b", items_p, runs_dir, out_dir, boot_b=100)
    assert m["gates"]["G1"]["ok"] is False
    assert m["gates"]["all_passed"] is False
    assert all(c["verdict"] == "not assessable (failed competence gate)" for c in m["primary"].values())


def test_zero_dev_to_confirmatory_leakage(tmp_path: Path, monkeypatch):
    """Perturbing confirmatory scores must NEVER alter dev calibration or dev debias parameters."""
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    items_p = _subset_items(tmp_path, n_dev_games=6, n_conf_games=8)
    runs_a = tmp_path / "runs_a"
    runs_b = tmp_path / "runs_b"

    SC.run_scoring("mistral-7b-v0.3", items_p, runs_a, partition="all")
    runs_b.mkdir(parents=True, exist_ok=True)
    # Copy G0 file and perturb ONLY confirmatory-split score rows in runs_b
    for g0p in runs_a.glob("g0_*.json"):
        (runs_b / g0p.name).write_text(g0p.read_text())
    conf_sids = {r["sid"] for r in IT.read_items(items_p) if r["split"] == "confirmatory"}
    rows = SC._read_jsonl(runs_a / "scores_mistral-7b-v0.3_shard00.jsonl")
    with open(runs_b / "scores_mistral-7b-v0.3_shard00.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            r2 = dict(r)
            if r2["sid"] in conf_sids:
                r2["L"] = float(r2["L"]) + 5.0
            f.write(json.dumps(r2) + "\n")

    ma = AN.analyse_model("mistral-7b-v0.3", items_p, runs_a, tmp_path / "out_a", boot_b=50)
    mb = AN.analyse_model("mistral-7b-v0.3", items_p, runs_b, tmp_path / "out_b", boot_b=50)
    assert ma["dev_calibration"] == mb["dev_calibration"]
    assert ma["dev_debias_diagnostic"] == mb["dev_debias_diagnostic"]
    assert ma["gates"] == mb["gates"]


def test_fit_platt_converges_extreme_negative_logits():
    """D2 regression: fit_platt must converge when mean(L) is strongly negative (e.g. -22)."""
    import numpy as np

    rng = np.random.default_rng(0)
    L = rng.normal(loc=-22.0, scale=4.5, size=4000)
    y = rng.binomial(1, 0.09, size=4000).astype(float)
    cal = AN.fit_platt(L, y)
    p = AN.apply_platt(L, cal)
    assert abs(float(p.mean()) - float(y.mean())) < 0.01
    assert cal["a"] < 0.1

