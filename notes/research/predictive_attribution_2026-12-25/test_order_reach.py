"""Tests for order_reach.py that use no archived outcomes."""
from order_reach import choice, menu, support, transition, upstream, works


def test_ties_and_fallback():
    actions = [2, 1, -2, -1]
    assert upstream(actions) == [-1, 1, -2, 2]
    assert choice(actions, [0, 0, 0, 0], 0) == (2, True)
    assert choice(actions, [0, 0, 0, 0], 0, True) == (-1, True)
    assert choice(actions, [1, 0, 1, 0], 0, True) == (-2, False)
    assert choice(actions, [1, 0, 1, 0], 0) == (2, False)


def test_failure_then_success():
    state = frozenset({2,1,-2,-1}),frozenset()
    assert not works(state,2)
    failed = transition(state,2)
    assert 2 not in menu(failed) and failed[0]==state[0]
    advanced = transition(failed,-1)
    assert 2 in menu(advanced) and works(advanced,1)
    assert not works(advanced,2)


def test_reachability():
    support.cache_clear()
    for depth, count, max_steps in [(2,4,9),(3,5,12),(3,6,18),(4,7,22),(4,8,30)]:
        # Include exactly the missing raw inputs, deepest tier first.
        pending = set(range(1,depth+1)) | set(range(-depth,-depth+count-depth))
        lo,hi,mean = support((frozenset(pending),frozenset()))
        assert (lo,hi) == (count,max_steps)
        assert lo < mean < hi
