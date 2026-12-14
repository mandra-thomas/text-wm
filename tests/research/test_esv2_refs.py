import math
from fractions import Fraction

from wf.research.esv2.refs import goal_effect, logit, logodds_closed, p_success_enum

SENSORS = [Fraction(6, 10), Fraction(3, 10), Fraction(1, 10), Fraction(3, 100), Fraction(1, 100)]


def test_closed_form_matches_enumeration():
    for pi in (Fraction(1, 2), Fraction(9, 10)):
        for f in SENSORS:
            for k in (1, 2, 3, 4):
                p = float(p_success_enum(pi, f, k))
                assert abs(logit(p) - logodds_closed(float(pi), float(f), k)) < 1e-9


def test_goal_effect_flat_in_evidence_strength_lr9():
    ref = logit(0.9 / 6) - logit(0.5 / 6)
    assert abs(ref - 0.663) < 1e-3
    for f in SENSORS:
        for k in (1, 2, 3):
            assert abs(goal_effect(Fraction(9, 10), Fraction(1, 2), f, k) - ref) < 1e-9


def test_decisive_sensor():
    assert p_success_enum(Fraction(9, 10), 0, 1) == 0
    assert goal_effect(Fraction(9, 10), Fraction(1, 2), 0) is None


def test_object_specific_sensor():
    # exact for the key, s10-like for the coin: one token, decisive for one query only
    f = {"key": Fraction(0), "coin": Fraction(1, 10)}
    assert p_success_enum(Fraction(1, 2), f["key"]) == 0
    p = float(p_success_enum(Fraction(1, 2), f["coin"]))
    assert abs(logit(p) - (logit(1 / 12) + math.log(0.1))) < 1e-9
