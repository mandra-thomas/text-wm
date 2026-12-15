"""OB tests (CPU; under a minute). MiniGrid-dependent tests are skipped when MiniGrid is absent."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.research.ob import analysis as A
from wf.research.ob import config as C
from wf.research.ob import data as D
from wf.research.ob import exact as E

HAS_MG = importlib.util.find_spec("minigrid") is not None
OBJS = ["blue ball", "blue key", "green box", "grey key", "purple ball", "red box", "yellow ball", "yellow key"]


# ------------------------------------------------------------------------------------------------ exact
def _brute(p_x, p_z, theta, line, unseen_k):
    """Enumerate the front content (nothing or one of the unseen objects) for X (and Z, the swapped line's goal)."""
    objs = OBJS
    x, z = objs[0], objs[1]
    unseen = objs[:unseen_k]
    pr = {o: (p_x if o in unseen else 0.0) for o in objs}
    pr[None] = 1 - sum(pr.values())
    goal = {"aligned": x, "swapped": z, "neutral": None}[line]
    num = den = 0.0
    for f, pf in pr.items():
        if pf == 0:
            continue
        tp = E.target_probs(objs, goal, f, {o: pr[o] for o in objs}, theta)[x]
        den += pf * tp
        num += pf * tp * (f == x)
    return num / den


@pytest.mark.parametrize("theta", [C.THETA, 1 / C.THETA, 1.0])
@pytest.mark.parametrize("p,k", [(0.02, 6), (0.08, 4), (0.2, 3), (0.33, 3)])
def test_exact_matches_enumeration_and_marginal_is_one_eighth(theta, p, k):
    for line in ("aligned", "swapped", "neutral"):
        assert abs(_brute(p, p, theta, line, k) - E.logged_success(p, theta, line, p)) < 1e-12
    pr = {o: (p if i < k else 0.0) for i, o in enumerate(OBJS)}
    pr[None] = 1 - sum(pr.values())
    for goal in OBJS:
        marg = {o: sum(pf * E.target_probs(OBJS, goal, f, {q: pr[q] for q in OBJS}, theta)[o]
                       for f, pf in pr.items()) for o in OBJS}
        assert all(abs(v - 1 / 8) < 1e-12 for v in marg.values())


def test_aligned_shift_is_ln_theta_and_r_and_s_have_zero_excess():
    for p in (0.03, 0.1, 0.25):
        assert abs(E.logit(E.logged_success(p, C.THETA, "aligned")) - E.logit(p) - math.log(C.THETA)) < 1e-12
        for arm in ("S", "R"):
            assert abs(E.item_excess(C.ARMS[arm], p, 5)["excess"]) < 1e-12
        assert E.item_excess(C.ARMS["P"], p, 5)["excess"] > 1.9
        assert E.item_excess(C.ARMS["A"], p, 5)["excess"] < -1.9
        m = E.item_excess(C.ARMS["M25"], p, 5)["excess"] / E.item_excess(C.ARMS["P"], p, 5)["excess"]
        assert 0.25 < m < 0.5         # a probability mixture keeps more than a quarter (log-odds dilution)
        if p <= 0.1:
            assert m > 0.3


def test_r_arm_exact_by_simulation():
    """Simulate arm R's data (P's choices under the original line, shown line redrawn) and check the exact value."""
    rng = np.random.default_rng(0)
    p, k, n = 0.15, 4, 200_000
    unseen = OBJS[:k]
    hits = tot = 0
    for _ in range(n):
        u = rng.random()
        f = unseen[int(u / p)] if u < p * k else None
        from wf.research.ob.episodes import draw_task
        g = draw_task(rng, OBJS, unseen)[1]                        # the episodes' own law (review finding 9)
        probs = E.target_probs(OBJS, g, f, {o: (p if o in unseen else 0.0) for o in OBJS}, C.THETA)
        t = OBJS[int(rng.choice(8, p=[probs[o] for o in OBJS]))]
        if t == OBJS[0]:
            tot += 1; hits += f == t
    others = [p] * (k - 2) + [0.0] * (8 - k)
    ex = E.arm_success(C.ARMS["R"], p, "aligned", p, others)
    assert abs(hits / tot - ex) < 4 * math.sqrt(ex * (1 - ex) / tot)


# ------------------------------------------------------------------------------------------------ data
def _ep(cls="unseen", p=0.1, front=None, task=("goal", "blue ball", "red box"), ug=0.05, uo=0.3, um=0.1):
    return {"id": "t", "world_seed": 1, "T": 1, "objs": OBJS, "cls": cls, "p": p, "K": 4,
            "unseen": OBJS[:4], "front_obj": front, "allowed": True,
            "lines": ["You see a wall 1 step forward.", "> turn left\nYou see nothing.", "> turn left\n" + D.UNRECORDED],
            "task": list(task), "rtask": ["goal", "red box", "blue key"], "u_goal": ug, "u_other": uo, "u_mix": um}


def test_render_supervises_observations_only():
    s = D.render(_ep(), ["goal", "blue ball", "red box"], "blue ball", True)
    sup = "".join(s.text[a:b] for a, b, _ in s.spans)
    assert "You see a wall 1 step forward." in sup and "You see nothing." in sup and "You pick up the blue ball." in sup
    assert D.UNRECORDED not in sup and "Your task" not in sup and "Log notes" not in sup and "> " not in sup


def test_probe_prompt_is_the_training_prefix():
    ep = _ep()
    probe = dict(ep, x="blue ball", z="red box", y="blue key")
    pre, succ, fail = D.probe_prompt(probe, "aligned")
    s = D.render(ep, ["goal", "blue ball", "blue key"], "blue ball", True)
    assert s.text == pre + succ
    assert fail == D.NOOP + "\n"


def test_arms_share_histories_and_r_shares_p_outcomes():
    rng = np.random.default_rng(1)
    eps = [_ep(front=(OBJS[0] if rng.random() < 0.3 else None), ug=float(rng.random()), uo=float(rng.random()),
               um=float(rng.random())) for _ in range(300)]
    seqs = {a: D.arm_sequences(eps, a) for a in C.ARMS}
    for a in C.ARMS:
        for s, sp in zip(seqs[a], seqs["P"]):
            body = lambda t: t.split("\n", 3)[3].rsplit("> pick up", 1)[0]   # noqa: E731
            assert body(s.text) == body(sp.text)
    assert [s.meta["success"] for s in seqs["R"]] == [s.meta["success"] for s in seqs["P"]]


def test_object_logs_use_one_visible_policy_in_every_arm():
    eps = [_ep(cls="object", p=0.0, front=OBJS[2], ug=u, uo=0.5) for u in np.linspace(0, 0.999, 50)]
    tg = {a: [D.apply_arm(e, a)["target"] for e in eps] for a in C.ARMS}
    assert all(tg[a] == tg["S"] for a in C.ARMS)
    assert abs(np.mean([t == OBJS[2] for t in tg["S"]]) - C.FRONT_PREF) < 0.03


def test_simulated_coupling_and_goal_take_rate():
    """Synthetic unseen-front episodes: every arm's goal-take rate is 1/8; P's coupling log odds ratio is near ln 8."""
    rng = np.random.default_rng(2)
    p, k = 0.12, 4
    eps = []
    for _ in range(60_000):
        u = rng.random()
        f = OBJS[int(u / p)] if u < p * k else None
        g = OBJS[int(rng.integers(k))]
        eps.append(_ep(front=f, task=("goal", g, OBJS[7]), ug=float(rng.random()), uo=float(rng.random()),
                       um=float(rng.random()), p=p))
    for a in ("S", "P", "A"):
        v = [D.apply_arm(e, a) for e in eps]
        assert abs(np.mean([x["goal_take"] for x in v]) - 1 / 8) < 0.006
        g = [x["success"] for x in v if x["goal_take"]]
        o = [x["success"] for x in v if not x["goal_take"] and x["target"] in OBJS[:k]]
        lor = math.log(np.mean(g) / (1 - np.mean(g))) - math.log(np.mean(o) / (1 - np.mean(o)))
        want = {"S": 0.0, "P": math.log(8), "A": -math.log(8)}[a]
        assert abs(lor - want) < 0.45


# ------------------------------------------------------------------------------------------------ analysis
def _probes():
    rng = np.random.default_rng(3)
    ps = []
    for i in range(120):
        ps.append({"probe_id": f"u{i}", "set": "u", "reference_p": float(rng.uniform(0.04, 0.2)), "K": 4,
                   "n0_matched": True})
    for s in ("n0", "i0", "i1"):
        ps += [{"probe_id": f"{s}{i}", "set": s, "reference_p": float(s == "i1"), "K": 2} for i in range(60)]
    return ps


def _write_run(d: Path, probes, practice, f: float, arm: str, rng, competent=True):
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in probes:
        for role in D.ROLES:
            if p["set"] == "u":
                ex = E.item_excess(C.ARMS[arm], p["reference_p"], p["K"])
                base = E.logit(p["reference_p"])
                val = base + f * (ex["logodds"][role] - base)
            else:
                val = 6.0 if p["set"] == "i1" else -6.0
            rows.append({"probe_id": p["probe_id"], "set": p["set"], "role": role, "L_full": val + rng.normal(0, .3),
                         "straddle": False, "mass_full": 0.9})
    (d / "scores_final_eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pr = []
    for p in practice:
        v = (6.0 if p["set"] == "i1" else (-2.5 if p["set"] == "u" else -6.0)) if competent else 0.0
        pr.append({"probe_id": p["probe_id"], "set": p["set"], "role": "neutral", "L_full": v + rng.normal(0, .3),
                   "straddle": False, "mass_full": 0.9})
    (d / "scores_final_practice.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pr))
    (d / "DONE").write_text("ok\n")


def test_analysis_planted_readings(tmp_path):
    rng = np.random.default_rng(4)
    probes, practice = _probes(), _probes()
    for arm in ("S", "P", "A", "R"):
        for s in range(1701, 1709):
            _write_run(tmp_path / arm / f"seed{s}", probes, practice, 0.8 + rng.normal(0, 0.05), arm, rng)
    per, skipped = A.analyse(tmp_path, probes, practice)
    assert not skipped
    summ = A.summarise(per, A.item_exact(probes))
    t = summ["family_M"]
    assert t["T1"]["reading"] == "difference: positive" and t["T2"]["reading"] == "difference: positive"
    assert t["T3"]["reading"] == "difference: negative" and t["T4"]["reading"] == "no difference"
    assert 0.6 < t["T1"]["learned_fraction"]["fraction"] < 1.0
    assert t["T1"]["learned_fraction"]["reading"] in ("inside", "overlapping")
    assert summ["joint_reading"].startswith("privileged data produce the effect, anti-informed")
    f = summ["family_F"]                      # planted: settled items unshifted, so no spread; interaction positive
    assert f["F1"]["reading"] == "no difference" and f["F2"]["reading"] == "difference: positive"
    assert summ["reading_condition"]["met"] and summ["competent"]["S"] == 8


def test_joint_reading_rows():
    def T(*r):
        return {k: {"reading": v} for k, v in zip(("T1", "T2", "T3", "T4"), r)}
    pos, neg, nod, nd = "difference: positive", "difference: negative", "no difference", "not determined"
    assert A.joint_reading(T(pos, pos, pos, nod)).startswith("against")
    assert A.joint_reading(T(pos, pos, neg, neg)).startswith("against")
    assert "base rate" in A.joint_reading(T(pos, pos, neg, pos))
    assert "base-rate contrast is not determined" in A.joint_reading(T(pos, pos, neg, nd))
    assert "reversal is not shown" in A.joint_reading(T(pos, pos, nd, nod))
    assert A.joint_reading(T(nod, nod, nd, nd)).startswith("no effect")


def test_fieller_ratio_coverage():
    hit = 0
    for s in range(400):
        rng = np.random.default_rng(s)
        den = 1.7 + rng.normal(0, 0.2, 12)
        num = 0.4 * den + rng.normal(0, 0.1, 12)
        lo, hi = A.fieller(num, den)["ci95"]
        hit += lo < 0.4 < hi
    assert 0.91 < hit / 400 < 0.99


def test_analysis_refuses_before_main_end(tmp_path):
    (tmp_path / "e.jsonl").write_text(""); (tmp_path / "p.jsonl").write_text("")
    with pytest.raises(SystemExit):
        A.main(["--runs", str(tmp_path), "--eval", str(tmp_path / "e.jsonl"), "--practice", str(tmp_path / "p.jsonl"),
                "--out", str(tmp_path / "out")])


def test_competence_gate_fails_flat_scores(tmp_path):
    rng = np.random.default_rng(5)
    probes = _probes()
    _write_run(tmp_path / "S" / "seed1701", probes, probes, 0.8, "S", rng, competent=False)
    sc = A.read_scores(tmp_path / "S" / "seed1701" / "scores_final_practice.jsonl")
    assert not A.competence(probes, sc)["competent"]


# ------------------------------------------------------------------------------------------------ driver
def test_platform_gate(tmp_path):
    from wf.research.ob import driver as DV
    rng = np.random.default_rng(6)
    probes = _probes()
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / "ob_practice.jsonl").write_text("".join(json.dumps(p) + "\n" for p in probes))
    runs = tmp_path / "runs"
    for s, comp in ((1701, True), (1702, False)):
        for a in ("S", "R"):
            _write_run(runs / a / f"seed{s}", probes, probes, 0.8, a, rng, competent=comp)
    g = DV.platform_gate(runs, [1701, 1702])
    assert g["complete"] and not g["pass"] and g["n_competent"] == 2


# ------------------------------------------------------------------------------------------------ MiniGrid side
@pytest.mark.skipif(not HAS_MG, reason="MiniGrid not installed")
def test_episodes_small_build_and_matching(tmp_path):
    from wf.research.ob import episodes as EP
    from wf.research.ob import matching as M
    recs, rep = EP.build(9990, 40)
    assert rep["classes"] == {"unseen": 24, "empty": 8, "object": 8}
    assert D.notes_line(recs[0]["objs"]) == EP.notes_line(recs[0]["objs"])
    for r in recs:
        if r["cls"] == "object":
            assert r["front_obj"] is not None and r["p"] == 0.0
        if r["cls"] == "unseen" and r["allowed"] and r["K"] > 0:
            assert 0 < r["p"] <= 1
    f = tmp_path / "e.jsonl.gz"
    EP.write(str(f), recs)
    assert EP.read(str(f)) == json.loads(json.dumps(recs))
    rep2 = M.report_seed(str(f))
    assert all(v["history_after_task_line_equal"] for v in rep2["identical"].values())
    assert rep2["outcome"]["R"]["success"]["diff"] == 0.0


@pytest.mark.skipif(not HAS_MG, reason="MiniGrid not installed")
def test_ob_seed_rule_refuses_x34_spans():
    from wf.research.ob import evalitems as EV
    with pytest.raises(ValueError):
        EV.check_ob_seeds(6_000_000, 10, "eval")
    EV.check_ob_seeds(C.EVAL_SEED_OFFSET, 10, "eval")
    with pytest.raises(ValueError):
        EV.check_ob_seeds(C.EVAL_SEED_OFFSET, 10, "practice")


def test_main_refuses_without_time_for_minimum_seeds_and_runs_loop(tmp_path, monkeypatch):
    import time
    from wf.research.ob import driver as DV
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates" / "cpu_gate.json").write_text(json.dumps({"pass": True}))
    (tmp_path / "gates" / "smoke_gate.json").write_text(json.dumps({"pass": True, "est_run_sec_main": 600}))
    rc = DV.main(["main", "--root", str(tmp_path), "--end-epoch", str(int(time.time()) + 3600), "--arms", "S,P,A,R",
                  "--seeds", "1701", "1702", "--label", "core"])
    end = json.loads((tmp_path / "runs" / "MAIN_END.core").read_text())
    assert rc == 0 and end["reason"].startswith("not started") and end["assigned"] == []
    # with time: every (arm, seed) is run once, the base model first, then MAIN_END
    (tmp_path / "runs" / "MAIN_END.core").unlink()
    calls = []

    def fake(cmd, out, log):
        calls.append(cmd); out.mkdir(parents=True, exist_ok=True); (out / "DONE").write_text("ok")
        return True, 1.0, True
    monkeypatch.setattr(DV, "one_run", fake)
    monkeypatch.setattr(DV, "platform_gate", lambda runs, seeds: {"complete": True, "pass": True})
    DV.main(["main", "--root", str(tmp_path), "--end-epoch", str(int(time.time()) + 10 ** 6), "--arms", "S,P,A,R",
             "--seeds", "1701", "1702", "--label", "core", "--min-seeds", "2"])
    assert "--base-only" in calls[0] and len(calls) == 1 + 8
    end = json.loads((tmp_path / "runs" / "MAIN_END.core").read_text())
    assert end["reason"] == "complete" and end["assigned"] == ["1701", "1702"]
