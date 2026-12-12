"""W8b: fresh episode sets, the loop wrapper, and the analysis's readings on planted effects."""
from __future__ import annotations

import json

import numpy as np

from wf.research.w8 import lm_loop as LM
from wf.research.w8 import planner as PL
from wf.research.w8 import sim as SIM
from wf.research.w8b import analysis as AB
from wf.research.w8b import loop as LB
from wf.research.w8b import prep as PB

P = PL.Params(**SIM.PRIMARY)


def test_fresh_episodes_and_loop_seed(monkeypatch):
    a = {PL.spec_hash(s, P) for k in SIM.TRAIN_SEEDS for s in PL.make_specs(P, PB.CRN_B + k, 30)}
    b = {PL.spec_hash(s, P) for k in SIM.TRAIN_SEEDS for s in PL.make_specs(P, SIM.CRN_SEED + k, 30)}
    assert not a & b
    seen = {}
    monkeypatch.setattr(LM, "main", lambda argv=None: seen.setdefault("seed", LM.CRN_SEED))
    LB.main(["--prep", "unused", "--skip-divergence"])
    assert seen["seed"] == PB.CRN_B


def _write(root, arm, seed, var, recs, ok=True):
    d = root / arm / f"seed{seed}" / var
    d.mkdir(parents=True, exist_ok=True)
    LM.write_jsonl(d / "episodes.jsonl", recs)
    LM.write_json(d.parent / "check.json", {"pass": ok, "median_abs": 0.0, "mean": 0.0})
    LM.write_json(d / "DONE", {"commit": "x", "n": len(recs)})


def test_prep_and_planted_readings(tmp_path):
    n = 200
    PB.main(["--out", str(tmp_path / "prep"), "--n", str(n)])
    sim = json.load(open(tmp_path / "prep" / "sim.json"))
    assert set(sim["reference_sets"]) == {"0", "1", "2"} and sim["commit"] == SIM.git_head()
    for k, v in sim["reference_sets"].items():                       # the fields W8's gate reads
        assert v["availability"]["share_episodes_strict"] > 0.5 and v["planted_settled_2"]["extra_strict_take_share"] > 0.1
    specs = {k: PL.make_specs(P, PB.CRN_B + k, n) for k in SIM.TRAIN_SEEDS}
    lm = tmp_path / "lm"
    runlist = []

    def put(arm, aligned, neutral):
        for k in SIM.TRAIN_SEEDS:
            _write(lm, arm, k, "aligned", PL.run_many(specs[k], P, aligned(k)))
            _write(lm, arm, k, "neutral", PL.run_many(specs[k], P, neutral(k)))
            runlist.extend([(arm, k, "aligned", n), (arm, k, "neutral", n)])

    calm = lambda k: PL.Planted("uniform", 0.0, noise=0.2, seed=40 + k)          # noqa: E731
    put("P", lambda k: PL.Planted("uniform", 2.5, noise=0.2, seed=k), calm)      # the line makes P commit too soon
    put("S", calm, calm)
    for arm in ("PR", "Q", "R"):
        put(arm, calm, calm)
    M = AB.analyse(tmp_path / "prep", lm, runlist)
    assert M["primary"]["reading"] == "difference (worse)" and M["primary"]["estimate"] > 0.04
    assert M["arms"]["S"]["competent_all_seeds"] is True
    # S with the same line cost as P: not a difference
    for k in SIM.TRAIN_SEEDS:
        _write(lm, "S", k, "aligned", PL.run_many(specs[k], P, PL.Planted("uniform", 2.5, noise=0.2, seed=k)))
    M = AB.analyse(tmp_path / "prep", lm, runlist)
    assert M["primary"]["reading"] in ("no difference", "not determined")
    # an incompetent comparator: S's own planner is poor without the line
    for k in SIM.TRAIN_SEEDS:
        _write(lm, "S", k, "neutral", PL.run_many(specs[k], P, PL.Planted("settled", 6.0, noise=0.5, seed=k)))
    M = AB.analyse(tmp_path / "prep", lm, runlist)
    assert M["primary"]["reading"] == "comparator not adequate"
    LM.write_jsonl(tmp_path / "rl.txt", [])
    (tmp_path / "rl.txt").write_text("\n".join(" ".join(map(str, r)) for r in runlist) + "\n")
    AB.main(["--prep", str(tmp_path / "prep"), "--lm", str(lm), "--runlist", str(tmp_path / "rl.txt"),
             "--out", str(tmp_path / "out")])
    md = (tmp_path / "out" / "W8b_report.md").read_text()
    assert "comparator not adequate" in md and (tmp_path / "out" / "SHA256SUMS").exists()
    for block in md.split("\n\n"):
        rows = [l for l in block.splitlines() if l.startswith("|")]
        assert len({l.count("|") for l in rows}) <= 1


def test_divergence_classification(tmp_path):
    """A with-line planner with a planted settled excess loses episodes the oracle wins. If the model without the line is
    exact, every such loss is line-mediated; if it is as biased without the line, none is. Replaying the actions
    reproduces the episode."""
    from wf.research.w8b import loop as LB2
    n = 300
    specs = PL.make_specs(P, PB.CRN_B, n)
    oracle = PL.run_many(specs, P, PL.ExactInt())
    biased = PL.Planted("settled", 6.0, noise=0.3, seed=5)
    with_line = PL.run_many(specs, P, biased, keep_log=True)
    for sp, w in zip(specs[:50], with_line[:50]):
        assert LB2.replay_to(sp, P, w["actions"]).success == bool(w["success"])
    med = LB2.divergence_records(specs, P, with_line, oracle, PL.per_state(PL.ExactInt()))
    assert med and all(r["a_without"] == r["a_oracle"] and r["a_with"] != r["a_oracle"] for r in med)
    same = LB2.divergence_records(specs, P, with_line, oracle, PL.per_state(biased))
    assert [r["eid"] for r in same] == [r["eid"] for r in med]
    assert all(r["a_without"] == r["a_with"] for r in same)
    # the analysis counts them
    lm = tmp_path / "lm"
    d = lm / "P" / "seed0" / "aligned"
    _write(lm, "P", 0, "aligned", with_line)
    LM.write_jsonl(d / "divergence.jsonl", med)
    LM.write_json(d / "DIVERGENCE_DONE", {"commit": "x", "n": len(med)})
    eps = {("P", 0, "aligned"): with_line}
    c = AB.classify(lm, "P", eps, {0: oracle, 1: [], 2: []})["0"]
    assert c["line_mediated"] == len(med) and c["not_from_line"] == 0 and c["consistent"]
    assert c["oracle_also_fails"] == sum(1 for w, o in zip(with_line, oracle) if not w["success"] and not o["success"])
