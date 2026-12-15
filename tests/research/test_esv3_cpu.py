"""ES-v3 CPU test world (wf.research.esv3.cpu): targets equal ES-v2's exact references; the hold-out rule of section 15."""
import math

import numpy as np

from wf.research.esv2 import world as W
from wf.research.esv3 import cpu as C


def _logit(p):
    return math.log(p / (1 - p))


def test_closed_form_targets_match_es_v2_exact_p():
    """The CPU world's closed form equals world.exact_p on template histories, for the ES-v2 sensors (observational,
    tilt included: ln 8 on aligned open takes in the coupled arm; 0 or 1 at settled cells)."""
    for d in (0, 1):
        for s in W.SENSORS:
            for g in (0, 1):
                for task in (0, 1, 2):
                    for locked in (False, True):
                        hist = [(("check", 1), locked), (("sense", s, 1), frozenset()), (("check", 2), False),
                                (("check", 3), False), (("check", 4), False)]
                        for arm, carm in (("null", "null"), ("coupled", "CS")):
                            want = W.exact_p(arm, task, hist, ("take", g, 1), d, 1)
                            f = W.miss(s, g, d)
                            if locked:
                                got = 0.0
                            else:
                                q = C.q_open(f)
                                got = (1 / (1 + math.exp(-(_logit(q) + math.log(8))))
                                       if (carm == "CS" and task == g and 0 < q < 1) else q)
                            assert abs(got - want) < 1e-9, (s, g, task, locked, arm, got, want)


def test_targets_and_hold_out_rule():
    assert abs(_logit(C.target("CS", 0, 0, False, False, C.S_IDX["h2"], 0)) - (_logit(C.q_open(0.1)) + math.log(8))) < 1e-9
    assert C.target("null", 0, 0, False, False, C.S_IDX["h2"], 0) == C.q_open(0.1)
    assert C.target("CS", 0, 0, True, False, None, 0) == 0.0 and C.target("CS", 0, 0, False, True, None, 0) == 1.0
    assert C.target("CS", 1, 1, False, False, C.S_IDX["os"], 1) == 0.0                 # os decisive object: settled
    ids, tpos, tgt = C.episodes("CHsym", 20000, 1801)
    task = ids[:, 1] - C.TASK0
    take = ids[:, 12]
    is_take = (take >= C.TAKE0) & (take < C.CHECK0)
    g = (take - C.TAKE0) // C.K
    aligned = is_take & (task == g)
    # no aligned take with a settled target (q = 0 or 1, tilt never applies there) survives in CHsym
    assert not np.any(aligned & ((tgt == 0) | (tgt == 1)))
    sens = ids[:, 4 + 0]
    ids_a, tpos_a, tgt_a = C.episodes("CHasym", 20000, 1801)
    ta = ids_a[:, 12]; ga = (ta - C.TAKE0) // C.K; al = (ta >= C.TAKE0) & (ta < C.CHECK0) & (task == ga)
    assert np.any(al & (tgt_a == 0))                                                       # kept in CHasym
    ids_c, tpos_c, tgt_c = C.episodes("CS", 20000, 1801)
    assert np.array_equal(ids_c[:, :12], ids[:, :12])                                     # common random numbers
    assert (tpos_c >= 0).sum() > (tpos >= 0).sum() > 0


def test_probe_set_and_estimands_on_exact_values():
    pl = C.probes(1800)
    assert len(pl) == (len(C.CELLS) - 2) * 24 * 3 + 2 * 12 * 3
    # exact learner of the null arm: d = exact log-odds (settled at the bound B)
    vals = []
    for cell, line, seq in pl:
        if cell == "base":
            v = C.BASE_LOGIT
        elif cell in ("ex", "os_settled", "lock"):
            v = C.B_SETTLED
        else:
            v = C.BASE_LOGIT - C.OPEN_X[cell]
        vals.append(v)
    e = C.estimands(C.cell_values(vals, pl))
    assert abs(e["slope_all"] - 1) < 1e-9 and abs(e["G_shallow"]) < 1e-12
    for r in C.ROUTES:
        assert e["routes"][r]["inside"] and abs(e["routes"][r]["D"]) < 1e-9 and abs(e["routes"][r]["R"] - 10) < 1e-9
