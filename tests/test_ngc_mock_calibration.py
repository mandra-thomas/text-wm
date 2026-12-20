"""NGC4666 mock calibration (design EXP2, section 11; implementation clarification 8; review finding B1).

The calibrated mock must reproduce the stored data: for every stored share it can reproduce (wave B real and swapped
against the neutral line, rq1 existence and both-named, lexsem carrier-controlled assertion and listed-word and the
uncontrolled assertion), planted at the stored means with the structure of that source's own estimates and the
stored item set's game sizes, the mock's 98.33% half-width (30 datasets, B = 2000, the study's `Readout.share`) must
lie within 15% of the stored half-width on average, with the stored half-width inside the mock's 5th to 95th
percentile range. Tolerance fixed after the validation spread was seen and before any reading rate was computed.
One stated exception, on the conservative side only: the uncontrolled assertion share of Llama-3.1-8B yes/no (the sum
of the carrier and carrier-controlled contrasts, which the mock draws conditionally independent given G) may be
wider than stored, by at most 25%.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wf.research.ngc import mock as M

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "ngc_validate_mock", ROOT / "notes" / "research" / "paperA_cpu" / "designs" / "EXP2_mock" / "validate_mock.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

WIDE_SIDE_ONLY = {("lexsem|llama3.1-8b|yn", "assert_unc")}


@pytest.fixture(scope="module")
def validation():
    return V.validate(n=30)


def test_every_reproducible_stored_share_is_validated(validation):
    got = {(r["key"], r["share_name"]) for r in validation["rows"]}
    assert len(got) == 29
    assert {k.split("|")[0] for k, _ in got} == {"waveB", "rq1", "lexsem"}


def test_calibrated_mock_reproduces_stored_half_widths(validation):
    bad = []
    for r in validation["rows"]:
        c, hw = r["calibrated"], r["stored_half_width"]
        if (r["key"], r["share_name"]) in WIDE_SIDE_ONLY:
            ok = 1.0 <= c["ratio_to_stored"] <= 1.25 and hw <= c["p95"]
        else:
            ok = 0.85 <= c["ratio_to_stored"] <= 1.15 and c["p05"] <= hw <= c["p95"]
        if not ok:
            bad.append((r["key"], r["share_name"], hw, c))
    assert bad == []


def test_legacy_mock_was_wider_than_stored(validation):
    """Finding B1's direction: the legacy (independent-noise) mock's half-widths exceed the calibrated mock's and the
    stored ones for every validated share."""
    for r in validation["rows"]:
        assert r["legacy"]["mean_half_width"] > r["calibrated"]["mean_half_width"], r
        assert r["legacy"]["ratio_to_stored"] > 1.0, r


def test_calibrated_draws_match_the_planted_structure():
    """One large dataset: G's mean, SD and ICC and the role contrast's SD ratio and item-level correlation with G."""
    spec = importlib.util.spec_from_file_location(
        "ngc_calibrate_mock", ROOT / "notes" / "research" / "paperA_cpu" / "designs" / "EXP2_mock" / "calibrate_mock.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    tr = M.stored_truth("llama3.1-8b", "cand", role=0.5)
    d = M.simulate({"cand": tr, "yn": M.stored_truth("llama3.1-8b", "yn")}, seed=1, game_sizes=[40] * 400)
    L = d.L["cand"]
    G = L["real"] - L["swapped"]
    st = C.structure(L["real_both"] - L["swapped_both"], G, d.games)
    want = tr.structure["contrasts"]["role"]
    assert abs(G.mean() - tr.G) < 0.1 and abs(st["G_sd"] / tr.sd - 1) < 0.05
    assert abs(st["sd_ratio"] - want["sd_ratio"]) < 0.05 and abs(st["rho_item"] - want["rho_item"]) < 0.05
    assert abs((L["real_both"] - L["swapped_both"]).mean() / G.mean() - 0.5) < 0.05


def _digest(d) -> str:
    x = hashlib.sha256()
    for r in sorted(d.L):
        for c in sorted(d.L[r]):
            x.update(np.ascontiguousarray(d.L[r][c]).tobytes())
    for r in sorted(d.succ_L):
        x.update(d.succ_L[r].tobytes())
    for c in sorted(d.mass):
        x.update(d.mass[c].tobytes())
    return x.hexdigest()


@pytest.mark.parametrize("kw, seed, digest", [
    ({"G": 0.0, "sd": 1.0}, 3, "63c57e0026b9716dcf7a8aec191937b5d7d2d16e76551a471f945901dbd37712"),
    ({"G": 1.5, "sd": 2.0, "role": 0.3}, 8, "835d54f62f9641b332efc9562402cceff5726411dfd9b0f1be6ad424e26e208b")])
def test_legacy_truth_keeps_the_legacy_generator(kw, seed, digest):
    """A Truth without a structure draws exactly as the mock did before the calibration (digests recorded from the
    pre-calibration module on 2026-12-20; the gate tests rely on it)."""
    d = M.simulate({r: M.Truth(**kw) for r in ("cand", "yn")}, seed=seed)
    assert M.Truth().structure is None and M.stored_truth("qwen3-8b", "cand").structure is not None
    assert _digest(d) == digest
