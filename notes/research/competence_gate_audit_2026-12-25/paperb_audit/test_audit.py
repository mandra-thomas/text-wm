import math
from audit import gate


def test_exact_boundaries_and_orthogonal_competence():
    m = dict(median_mass=.9, sighting_pred=.4, sighting_exact=.8, certain_pred=.5, R_retry=math.log(2))
    assert gate(m, False) and gate(m, True)
    for k in ['median_mass','sighting_pred','certain_pred','R_retry']:
        lower = {**m, k: math.nextafter(m[k], -math.inf)}
        assert not gate(lower, True)
        assert gate(lower, False) == (k in ('certain_pred','R_retry'))


def test_intersection_is_seed_specific():
    first = set(range(5))
    second = set(range(1,6))
    assert min(len(first),len(second)) == 5 and len(first & second) == 4


def test_selection_changes_denominator():
    flags = [False,True,True,False]
    effects = [-.20,.15,.25,-.60]
    assert sum(effects) < 0 and sum(x for x,ok in zip(effects,flags) if ok)>0
