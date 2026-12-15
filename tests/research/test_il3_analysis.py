"""IL3 analysis on planted results: every reading can occur, and a failed gate blocks a reading."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wf.research.il3.measure import BINS  # noqa: F401  (the analysis reads measures of this module)

spec = importlib.util.spec_from_file_location("il3_analysis", Path(__file__).parents[2] / "scripts/research/IL3_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
plans = importlib.util.spec_from_file_location("il3_plans", Path(__file__).parents[2] / "scripts/research/IL3_plans.py")
PL = importlib.util.module_from_spec(plans)
plans.loader.exec_module(PL)


def fake(plan, effect, noise=0.02, competent=True):
    """effect[(arm, collector)] -> (measure, late feedback minus frozen policy)."""
    rng = np.random.default_rng(0)
    out = []
    for line in plan:
        rounds = []
        for k in range(8):
            r = {m: float(rng.normal(0, noise)) for m in A.SECONDARY}
            ok = competent if isinstance(competent, bool) else line["arm"] not in competent
            r.update(on_kl_obs=0.01 if ok else 0.09, on_kl_blind=0.2, on_auc=0.99, kl_obs=0.01, kl_blind=0.2, auc_named=0.97,
                     auc_explore=0.97)
            e = effect.get((line["arm"], line["collector"]))
            if e and line["loop"] == A.FB and k > 0:
                r[e[0]] += e[1]
            rounds.append(r)
        out.append({"config": line, "rounds": rounds, "start": dict(rounds[0])})
    return out


@pytest.fixture(scope="module")
def plan():
    return PL.main_plan({"share": 0.25}, 0.5)


def test_plan_is_complete_and_unique(plan):
    import json
    assert len({json.dumps(p, sort_keys=True) for p in plan}) == len(plan)
    for _, a, c, _, _, gate in A.PRIMARY:
        for lp in (A.FB, A.FP):
            assert sum(p["arm"] == a and p["collector"] == c and p["loop"] == lp for p in plan) == 24
        assert any(p["arm"] == gate and p["collector"] == "same" and p["loop"] == A.FP for p in plan)


def test_readings(plan):
    eff = {("hub", "informed"): ("excess", -0.6), ("hub", "anti"): ("excess", +0.6),
           ("no_rehearsal", "informed"): ("settled_named", -0.02)}
    o, md = A.analyse(fake(plan, eff), None)
    r = {e["name"]: e["reading"] for e in o["primary"]}
    assert r["P1"] == "prediction holds" and r["P2"] == "opposite to the prediction"
    assert "smaller than the margin" in r["P3"] and r["P4"].startswith("no difference")
    assert "P1" in md
    o, _ = A.analyse(fake(plan, {}, noise=3.0), None)
    assert all(e["reading"] == "not determined" or "holds" in e["reading"] or "opposite" in e["reading"] for e in o["primary"])


def test_failed_gate_blocks(plan):
    o, _ = A.analyse(fake(plan, {("hub", "informed"): ("excess", -0.6)}, competent=("hub",)), None)
    r = {e["name"]: e["reading"] for e in o["primary"]}
    assert r["P1"].startswith("not interpretable") and r["P2"].startswith("not interpretable")
    assert not r["P3"].startswith("not interpretable")
