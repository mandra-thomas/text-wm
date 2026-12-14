"""Tests of RR's per-seed quantities and readings (scripts/research/RR_retry_registration.py). Synthetic data only."""
import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "RR_retry_registration.py"
_s = importlib.util.spec_from_file_location("RR", _p)
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)


def _rows(n, reg, g, gp=0.0):
    return {(f"s{i}", f"t{i}"): (reg[i], g[i], gp) for i in range(n)}


def test_flat_offset_has_zero_pattern_and_the_offset_as_level():
    n, rng = 100, np.random.default_rng(0)
    x = {(f"s{i}", f"t{i}"): v for i, v in enumerate(rng.normal(1.5, 0.4, n))}
    arm = _rows(n, [9.0] * n, [0.5] * n)
    comp = _rows(n, [9.0] * n, [0.0] * n)
    v = R.seed_values(arm, comp, x, 2.0)
    assert abs(v["level"] - 0.5) < 1e-12 and abs(v["pattern"]) < 1e-12 and v["n_items"] == n


def test_inherited_twin_excess_has_pattern_one():
    n, rng = 100, np.random.default_rng(1)
    xv = rng.normal(1.5, 0.4, n)
    x = {(f"s{i}", f"t{i}"): v for i, v in enumerate(xv)}
    arm = _rows(n, [9.0] * n, list(0.6 * xv))
    comp = _rows(n, [9.0] * n, [0.0] * n)
    assert abs(R.seed_values(arm, comp, x, 2.0)["pattern"] - 0.6) < 1e-9


def test_stratum_needs_registration_in_both_runs_and_enough_items():
    n = 30
    x = {(f"s{i}", f"t{i}"): float(i) for i in range(n)}
    arm = _rows(n, [5.0] * 15 + [0.5] * 15, [1.0] * n)
    comp = _rows(n, [5.0] * n, [0.0] * n)
    assert R.seed_values(arm, comp, x, 2.0) is None              # 15 items < MIN_ITEMS
    assert R.seed_values(arm, comp, x, 0.1)["n_items"] == 30
    assert R.seed_values(arm, comp, x, None)["n_items"] == 30


def test_joint_readings():
    pos, neg, neg_n = "difference (positive)", "difference (negative)", "difference (positive, within the margin: negligible)"
    assert R.joint("no difference", pos, +1).startswith("no settled goal effect")
    assert R.joint(neg_n, pos, +1).startswith("no settled goal effect")
    assert R.joint(pos, pos, +1).startswith("pattern spread")
    assert R.joint(pos, "no difference", +1).startswith("flat offset")
    assert R.joint(pos, neg_n, +1).startswith("flat offset")
    assert R.joint(pos, "not determined", +1).startswith("a settled goal effect")
    assert R.joint(neg, pos, -1).startswith("pattern spread")
    assert R.joint(pos, pos, -1).startswith("opposite")
    assert R.joint("seeds disagree in sign; not determined", pos, +1) == "not determined"


def test_tests_and_holm_mark_too_few_seeds_not_computed():
    fam = {"a": R.tests({1: {"level": 0.3, "pattern": 0.5}, 2: {"level": 0.4, "pattern": 0.6}})}
    R.apply_holm(fam)
    assert fam["a"]["level"]["reading"] == "not computed"
