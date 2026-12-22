"""LM stage B: analysis rules, run lists, pre-flight and failure skipping (review fixes, 2026-12-22)."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts/research" / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


A = _load("LM_analysis_t", "LM_analysis.py")
RL = _load("LM_runlists_t", "LM_runlists.py")
from wf.research.lm import preflight as PF  # noqa: E402


def _read(vals, margin):
    t = {"X": A.seed_test(vals, margin)}
    A.holm(t)
    return t["X"]


def test_zero_sd_reads_no_difference():
    t = _read([0.0] * 6, 0.10)
    assert t["p"] == 1.0 and t["ci90"] == [0.0, 0.0]
    assert t["reading"] == "no difference (within the margin)"
    assert _read([0.3] * 6, 0.10)["reading"] == "not determined"          # identical but outside the margin


def test_known_t_test():
    t = A.seed_test([1.0, 2.0, 3.0, 4.0], 0.1)                             # mean 2.5, sd 1.291, t 3.873, df 3
    assert math.isclose(t["mean"], 2.5) and math.isclose(t["p"], 0.030466, rel_tol=1e-3)


def test_nonfinite_refused():
    with pytest.raises(ValueError):
        A.seed_test([0.1, float("nan"), 0.2, 0.3], 0.1)
    with pytest.raises(ValueError):
        A.seed_test([0.1, float("inf"), 0.2, 0.3], 0.1)


def test_fewer_than_four_seeds_not_computed():
    assert A.seed_test([0.1, 0.2, 0.3], 0.1)["reading"] == "not computed"


def test_verdict_rule():
    d = lambda r, m=0.0: {"reading": r, "mean": m}                         # noqa: E731
    neg, pos = d("difference", -0.2), d("difference", 0.2)
    none, negl, nd = d("no difference (within the margin)"), d("difference (negligible)", -0.01), d("not determined")
    assert A.accounts_verdict(neg, neg) == "(b) better separation"
    assert A.accounts_verdict(none, nd) == "(a) better learner of the logged data"
    assert A.accounts_verdict(negl, pos) == "(a) better learner of the logged data"   # negligible counts as none
    assert A.accounts_verdict(pos, none) == "(a) better learner of the logged data"
    assert A.accounts_verdict(none, neg) == "neither"
    assert A.accounts_verdict(neg, none) == "neither"
    assert A.accounts_verdict(nd, nd) == "neither"


def test_nonfinite_run_is_unreadable(tmp_path):
    f = tmp_path / "scores_final.jsonl"
    rows = [{"probe_id": "p1", "role": "neutral", "L_full": float("nan"), "mass_full": 0.99},
            {"probe_id": "p2", "role": "neutral", "L_full": 0.5, "mass_full": 0.99}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = A.run_metrics(f, SimpleNamespace(P={"p1": None, "p2": None}), "r0")
    assert m == {"n_nonfinite": 1, "readable": False}


def test_expected_runs_tiers():
    e, x = A.expected_runs("preferred"), A.expected_runs("expanded")
    assert sum(map(len, (v for k, v in e.items() if k.startswith("qwen3-8b/")))) == 60
    assert not any(k.startswith("qwen3-8b-n") for k in e)
    assert sum(map(len, (v for k, v in x.items() if k.startswith("qwen3-8b-n")))) == 18


def test_runlist_counts():
    lr = {"qwen3-8b": 3e-4, "qwen3-14b": 3e-4, "olmo2-7b": 3e-4}
    P, X = RL.main_lists(lr), RL.main_lists(lr, "expanded")
    assert {m: len(L) for m, L in P.items()} == {"qwen3-8b": 60, "qwen3-1.7b": 18, "qwen3-14b": 12, "olmo2-7b": 12}
    assert len(X["qwen3-8b"]) == 78
    assert all(s.get("probes_sha") in RL.SHA.values() for L in X.values() for s in L)
    resc = [s for s in P["qwen3-1.7b"] if s.get("rescore")]
    assert len(resc) == 9 and all(s["id"].startswith("qwen3-1.7b-rescore/") and s["steps"] == 0 for s in resc)
    ids = [s["id"] for L in X.values() for s in L]
    assert len(ids) == len(set(ids))
    # the analysis's expected 8B seeds equal the list's
    e = A.expected_runs("preferred")
    got = {}
    for s in P["qwen3-8b"]:
        got.setdefault(f"qwen3-8b/{s['arm']}", []).append(s["seed"])
    assert got == {k: v for k, v in e.items() if k.startswith("qwen3-8b/")}
    c = list(RL.calib("qwen3-14b", ["1e-4", "3e-4"], [1300, 1301]))
    assert len(c) == 4 and all(s["probes_sha"] == RL.SHA["calib"] and s["roles"] == ["neutral"] for s in c)


def test_preflight_sha(tmp_path):
    pf = tmp_path / "probes.jsonl"; pf.write_text('{"x": 1}\n')
    good = hashlib.sha256(pf.read_bytes()).hexdigest()
    spec = {"id": "m/r0/seed1", "probes": str(pf), "probes_sha": good}
    assert PF.problems([spec]) == []
    assert len(PF.problems([dict(spec, probes_sha="0" * 64)])) == 1
    assert len(PF.problems([dict(spec, plan=str(tmp_path / "none.json"))])) == 1
    assert len(PF.problems([dict(spec, rescore=str(tmp_path / "noadapter"))])) == 1
    assert len(PF.problems([dict(spec, probes=str(tmp_path / "missing.jsonl"))])) == 1


def test_failed_twice_is_skipped(tmp_path):
    pytest.importorskip("torch")
    from wf.research.lm import train as T
    assert not T.given_up(tmp_path)
    (tmp_path / "FAILED_1").write_text("x")
    assert not T.given_up(tmp_path)
    (tmp_path / "FAILED_2").write_text("x")
    assert T.given_up(tmp_path)


def test_selectivity_known_values():
    naive = {"g_sighted": 1.6, "g_unsighted": 2.4}
    assert math.isclose(A.selectivity(naive, {"g_sighted": 0.8, "g_unsighted": 1.2}), 0.0, abs_tol=1e-12)  # global shrink
    # perfect correction: r_s = 0, r_u = legit / (legit + excess) = 0.72 / 2.4
    assert math.isclose(A.selectivity(naive, {"g_sighted": 0.0, "g_unsighted": 0.72}), 0.3)
    assert A.selectivity({"g_sighted": 0.2, "g_unsighted": 2.4}, {"g_sighted": 0.0, "g_unsighted": 0.72}) is None
    assert set(A.SCALE) == {"C1", "C3", "C4", "C5", "C6", "C7", "C8"} and A.MARGIN["selectivity"] == 0.10
