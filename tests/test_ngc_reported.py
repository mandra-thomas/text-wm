"""NGC4666: quantities section 4/5 pre-specify for the report (review M6): the yes/no item share on every yes/no nats
contrast, the pooled take-against-others verb stratum, and permutation p-values and shares of G on the bracket split.
"""
from __future__ import annotations

import numpy as np

from wf.research.ngc import analysis as An
from wf.research.ngc import mock as M
from wf.research.ngc.params import READOUTS, Params

BOUNDS = (-0.25, 0.25, 0.75, 1.25)
LEVEL = 1 - 0.05 / 3
PARAMS = Params(100.0, "included", "plain_only", BOUNDS,
                {m: LEVEL for m in ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "ministral3-8b-it")}, "test")


def test_reported_quantities():
    d = M.simulate({r: M.stored_truth("llama3.1-8b", r, role=0.5) for r in READOUTS}, seed=5)
    yn, cand = An.table_from_mock(d, "yn"), An.table_from_mock(d, "cand")
    out = An.analyse_readout(yn, "llama3.1-8b", "yn", PARAMS, True, B=300, permutations=True)
    # (i) item share on yes/no contrasts, by value, with a CI from the shared draws; absent on the two-candidate one
    G = out["G"]
    want = float(np.mean(yn.L["real"] > yn.L["swapped"]))
    assert abs(G["item_share"]["estimate"] - want) < 1e-12
    lo, hi = G["item_share"]["ci"]
    assert 0 <= lo <= want <= hi <= 1
    s1 = out["splits"]["G_vs_neutral"]["first"]
    assert "item_share" in s1 and "item_share" in out["vs_reference_lines"]["real vs neutral"]
    oc = An.analyse_readout(cand, "llama3.1-8b", "cand", PARAMS, False, B=300, secondary=False, permutations=False)
    assert "item_share" not in oc["G"]
    # (ii) pooled verb stratum: take against move, heat, cool and clean, beside the per-verb strata
    v = yn.meta["verb"]
    assert out["strata"]["verb_not_take"]["n"] == int(np.isin(v, ("move", "heat", "cool", "clean")).sum())
    assert out["strata"]["verb_take"]["n"] + out["strata"]["verb_not_take"]["n"] == len(yn.ids)
    assert {"verb_move", "verb_heat", "verb_cool", "verb_clean"} <= set(out["strata"])
    # (iii) the bracket single-assertion split carries permutation p-values and shares of G
    sp = out["bracket"]["single_pair_vs_neutral"]
    assert 0 < sp["first"]["perm_p"] <= 1 and 0 < sp["second"]["perm_p"] <= 1
    assert abs(sp["first_share_of_G"] - sp["first"]["estimate"] / G["estimate"]) < 1e-12
