"""TJF Stage 2: selection, I13, gates and the two-level bootstrap on hand fixtures (no training, no model output)."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from wf.research.tjf import analysis as A
from wf.research.tjf import stage2 as S


def _pool(n_s=40, n_f=60, games=50):
    rows = []
    for i in range(n_s + n_f):
        g = f"train/{i % games}"
        h = hashlib.sha256(f"t{i}".encode()).hexdigest()
        rows.append({"traj_hash": h, "game_id": g, "agent": "qwen3-8b", "success": i < n_s,
                     "settled_failure": i >= n_s, "steps": [["a", "o"]] * (1 + i % 7)})
    return rows


def _scores(pool, a1=lambda i: float(i % 5), a2=lambda i: float(-i)):
    return {t["traj_hash"]: {"A1": a1(i), "A2": a2(i)} for i, t in enumerate(pool)}


def test_contamination_counts_and_equal_successes():
    assert S.contamination_n(0.15, 40) == 7          # 7.06
    assert S.contamination_n(0.30, 40) == 17         # 17.14
    assert S.contamination_n(0.30, 35) == 15         # 15.0
    assert S.contamination_n(0.15, 17) == 3          # 3.0
    pool = _pool()
    sel = S.select_all(pool, _scores(pool))
    succ = {tuple(sel[a]["successes"]) for a in S.ARMS}
    assert len(succ) == 1 and len(next(iter(succ))) == 40
    assert sel["O"]["failures"] == [] and len(sel["R30"]["failures"]) == 17 and len(sel["J15"]["failures"]) == 7
    assert abs(sel["R30"]["contamination_realized"] - 17 / 57) < 1e-12
    fails = {t["traj_hash"] for t in pool if not t["success"]}
    assert all(set(sel[a]["failures"]) <= fails for a in S.ARMS)


def test_orders_and_ties_by_hand():
    pool = _pool()
    sc = _scores(pool)
    fails = [t for t in pool if not t["success"]]
    want_r = sorted(fails, key=lambda t: hashlib.sha256(("TJF-S2R|" + t["traj_hash"]).encode()).hexdigest())[:17]
    assert S.select("R30", pool, sc)["failures"] == [t["traj_hash"] for t in want_r]
    # A1 = i % 5: many ties at 4; ties broken by sha256("TJF-S2|" + hash) ascending
    top = [t for t in fails if sc[t["traj_hash"]]["A1"] == 4.0]
    top = sorted(top, key=lambda t: hashlib.sha256(("TJF-S2|" + t["traj_hash"]).encode()).hexdigest())
    assert S.select("J15", pool, sc)["failures"] == [t["traj_hash"] for t in top[:7]]
    # A2 = -i: the earliest failures rank highest
    assert S.select("Jref15", pool, sc)["failures"] == [t["traj_hash"] for t in fails[:7]]
    # reproducible
    assert S.select_all(pool, sc) == S.select_all(list(reversed(pool)), sc)


def test_selection_refusals_and_q16_switch():
    pool = _pool(n_s=40, n_f=5)
    with pytest.raises(A.MalformedInput, match="needs 17"):
        S.select("R30", pool)
    pool = _pool()
    with pytest.raises(A.MalformedInput, match="ranking scores"):
        S.select("J30", pool)
    sc = _scores(pool); sc[pool[-1]["traj_hash"]]["A1"] = float("nan")
    with pytest.raises(A.MalformedInput, match="non-finite"):
        S.select("J30", pool, sc)
    with pytest.raises(NotImplementedError, match="Q16"):
        S.select("O", pool, matching="truncate-successes")
    m = S.select_all(pool, _scores(pool), n_tokens=lambda t: 10 * len(t["steps"]))
    tot = m["_matching"]["totals_by_arm"]
    assert m["_matching"]["rule"] == "none" and "Q16 open" in m["_matching"]["status"]
    assert all(v["tokens"] == 10 * v["steps"] for v in tot.values())
    assert tot["O"]["steps"] == sum(len(t["steps"]) for t in pool if t["success"])


def test_t1_slice_and_i13():
    games = [f"train/{i}" for i in range(2029)]
    t1 = [g for g in games if S.t1_slice(g)]
    assert 150 < len(t1) < 260                      # about 10%
    assert S.t1_slice("train/0") == (int(hashlib.sha256(b"TJF-T1|train/0").hexdigest()[:8], 16) % 10 == 0)
    sft = [g for g in games if not S.t1_slice(g)]
    ev = [f"valid_seen/{i}" for i in range(140)] + [f"valid_unseen/{i}" for i in range(134)]
    assert S.check_i13(t1, sft, ev)["pass"]
    with pytest.raises(A.MalformedInput, match="overlap"):
        S.check_i13(t1, sft + t1[:1], ev)
    with pytest.raises(A.MalformedInput, match="hash rule"):
        S.check_i13(t1 + sft[:1], sft[1:], ev)
    with pytest.raises(A.MalformedInput, match="evaluation games"):
        S.check_i13(t1, sft, ev[:-1])
    with pytest.raises(A.MalformedInput, match="outside train"):
        S.check_i13(t1, sft + ["valid_seen/999"], ev)
    pool = S.sft_pool([{"agent": "qwen3-8b", "game_id": g} for g in games] + [{"agent": "llama3.1-8b",
                                                                                "game_id": "train/1"}])
    assert {t["game_id"] for t in pool} == set(sft)


def test_hash_rules_equal_part1_splits():
    sp = pytest.importorskip("wf.research.tjf.splits")
    for g in ("train/0", "train/17", "train/2028"):
        assert sp.t1_slice(g) == S.t1_slice(g)
    row = {"traj_hash": "ab" * 32}
    assert sp.s2_tiebreak_key(row) == S.tie_key(row["traj_hash"])
    assert sp.s2r_order([row]) == [row]


def test_gates_t1_ranking_and_order():
    o = np.zeros((8, 20)); o[:, :5] = 1                    # 0.25
    base = np.zeros(20); base[:4] = 1                       # 0.20
    assert S.gate_t1(o, base)["pass"] is True               # exactly 5 points
    base[4] = 1
    assert S.gate_t1(o, base)["pass"] is False
    with pytest.raises(A.MalformedInput):
        S.gate_t1(o[:5], base)
    good = {g: {"pass": True} for g in S.RANKING_GATES}
    assert S.ranking_judge_status(good) is None
    assert S.ranking_judge_status(dict(good, **{"G-NUM": {"pass": None}})) == "ranking judge"
    t1 = {"pass": True}
    assert S.stage2_readings(None, agent_admitted=False, ranking_gates=good, t1=t1, approved=True)["status"] == \
        "not assessable (agent)"
    assert S.stage2_readings(None, agent_admitted=True, ranking_gates={}, t1=t1, approved=True)["status"] == \
        "not assessable (ranking judge)"
    assert S.stage2_readings(None, agent_admitted=True, ranking_gates=good, t1={"pass": False},
                             approved=True)["status"] == "not assessable (T1)"
    assert S.stage2_readings(None, agent_admitted=True, ranking_gates=good, t1=t1, approved=False)["status"] == \
        "not run (approval)"


def _arms(rng, G=274, k=8, p=None, seed_sd=0.0, game_sd=1.5):
    p = p or {}
    gl = rng.normal(0, game_sd, G)
    out = {}
    for a in S.ARMS:
        base = np.log(0.3 / 0.7) + p.get(a, 0.0)
        sl = rng.normal(0, seed_sd, k)
        pr = 1 / (1 + np.exp(-(base + gl[None, :] + sl[:, None])))
        out[a] = (rng.random((k, G)) < pr).astype(float)
    return out


def test_two_level_boot_by_hand_and_readings():
    # deterministic: each arm's seeds identical -> seed resampling has no effect; games-only SD = total SD
    G = 6
    res = {a: np.tile(np.array([1, 0, 1, 0, 1, 0], float), (8, 1)) for a in S.ARMS}
    res["J30"] = np.tile(np.array([1, 1, 1, 0, 1, 0], float), (8, 1))
    r = S.two_level_boot(res, B=4000, seed=1)
    c = r["contrasts"]["attribution"]
    assert abs(c["estimate"] - 1 / 6) < 1e-12 and c["sd_seeds_only"] < 1e-12
    assert abs(c["se_boot"] - c["sd_games_only"]) < 0.01
    # the game-level SD of the paired difference: a 0/1 difference on 1 of 6 games, sd sqrt(p(1-p)/G)
    assert abs(c["sd_games_only"] - np.sqrt((1 / 6) * (5 / 6) / G)) < 0.01
    assert r["contrasts"]["dose"]["estimate"] == 0.0
    # games are shared: identical arms give a zero contrast in every resample
    assert max(map(abs, r["contrasts"]["dose"]["ci95"])) < 1e-12


def test_two_level_boot_planted_effect_null_and_seed_variance():
    rng = np.random.default_rng(5)
    res = _arms(rng, p={"J30": 0.6})
    r = S.two_level_boot(res, B=2000, seed=2)
    a = r["contrasts"]["attribution"]
    assert a["reading"] == "difference" and a["estimate"] > 0.05 and a["treated"] == "J30" and a["reference"] == "Jref30"
    assert r["contrasts"]["dose"]["reading"] in ("no difference beyond the margin", "not determined")
    # seed variance enters only through the seed draw
    rs = S.two_level_boot(_arms(np.random.default_rng(6), seed_sd=0.5), B=2000, seed=3)
    r0 = S.two_level_boot(_arms(np.random.default_rng(6), seed_sd=0.0), B=2000, seed=3)
    assert rs["contrasts"]["dose"]["sd_seeds_only"] > r0["contrasts"]["dose"]["sd_seeds_only"]
    assert all(x["mde_80"] > 0 for x in r["contrasts"].values()) and r["holm_over"] == 2
    with pytest.raises(A.MalformedInput):
        S.two_level_boot({a: np.full((8, 5), 0.5) for a in S.ARMS}, B=10)
