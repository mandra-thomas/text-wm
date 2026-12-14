"""Tests of the DR3p perturbation check's perturbations (scripts/research/DR3p_perturb.py)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "DR3p_perturb.py"
_spec = importlib.util.spec_from_file_location("DR3p_perturb", _p)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def _cache(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    c = {}
    for i in range(n):
        p = rng.uniform(0.05, 0.95)
        c[(0, ((("look", i), frozenset()),), ("take", i % 2, 1 + i % 6))] = np.array([p, 1 - p])
    for i in range(50):
        d = rng.dirichlet(np.ones(4)); d[1] = 0.0; d /= d.sum()
        c[(0, ((("check", i), False),), ("look", 1 + i % 6))] = d
    return c


def _lg(p):
    return math.log(p) - math.log1p(-p)


def test_zero_sigma_is_identity():
    c = _cache(200)
    out = M.perturb_noise(M.Packed(c), 0.0, np.random.default_rng(1))
    assert all(np.allclose(out[k], c[k]) for k in c)


def test_binary_logit_noise_has_sd_sigma_and_zeros_stay_zero():
    c = _cache()
    out = M.perturb_noise(M.Packed(c), 0.25, np.random.default_rng(2))
    d = np.array([_lg(out[k][0]) - _lg(c[k][0]) for k in c if len(c[k]) == 2])
    assert abs(d.mean()) < 0.02 and abs(d.std() - 0.25) < 0.02
    assert all(out[k][1] == 0.0 and abs(out[k].sum() - 1) < 1e-12 for k in c if len(c[k]) == 4)


def test_draw_does_not_depend_on_dict_order():
    c = _cache(300)
    c2 = dict(reversed(list(c.items())))
    a = M.perturb_noise(M.Packed(c), 0.1, np.random.default_rng(3))
    b = M.perturb_noise(M.Packed(c2), 0.1, np.random.default_rng(3))
    assert all(np.allclose(a[k], b[k]) for k in c)


def test_shift_moves_goal_takes_only():
    c = _cache(300)
    out = M.shift_goal_takes(c, 0.25)
    for k in c:
        if M.is_goal_take(k):
            assert abs(_lg(out[k][0]) - _lg(c[k][0]) - 0.25) < 1e-9
        else:
            assert np.array_equal(out[k], c[k])


def test_vectorised_shift_equals_loop():
    c = _cache(300)
    a = M.shift_goal_takes(c, 0.25)
    b = M.shift_goal_takes(c, 0.25, M.Packed(c))
    assert all(np.allclose(a[k], b[k], rtol=0, atol=1e-12) for k in c)
