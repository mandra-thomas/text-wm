"""TJF part 3: analysis on planted data and hand fixtures (no model output)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tests.planted import tjf_plant as P
from wf.research.tjf import analysis as A

B = 300
GOOD = {"G4": {"pass": True, "readers": ["model", "human"]}, "G-NUM": {"pass": True, "value": {"mean": 1e-4}},
        "G-W": {"pass": True}, "G-FACT": {"pass": True}}
AGENTS = ["qwen3-8b", "llama3.1-8b"]


def ctx(**kw):
    base = dict(model="llama3.1-8b", pop="B", pres="event", B=B, gates_file=dict(GOOD), admitted=AGENTS,
                g4_readers=["Qwen3.8-27B", "human reader"])
    base.update(kw)
    return A.Ctx(**base)


def data(**kw):
    tr, rows = P.make(**kw)
    return A.Data.from_rows(tr, rows)


def oracle(fn, plant, n_games=3000, **kw):
    """The estimand's value under the generating model, from one very large independent draw."""
    big = data(plant=plant, n_games=n_games, seed=999, **kw)
    return fn(big.subset(~big.dev))


# ------------------------------------------------------------------------------------------ planted effects
UNIFORM = {"A3": (0.6, 0.6)}           # the same shift on both classes
SPECIFIC = {"A3": (0.6, 0.0)}          # failures only


@pytest.mark.parametrize("plant,kind", [(UNIFORM, "uniform"), (SPECIFIC, "specific")])
def test_planted_shifts_recovered_by_every_endpoint(plant, kind):
    d = data(plant=plant, seed=3)
    ev = d.subset(~d.dev)
    sF = A.shift(ev, "P2", cls="F", B=B, seed=1)
    sS = A.shift(ev, "P2", cls="S", B=B, seed=2)
    assert sF["ci95"][0] <= 0.6 <= sF["ci95"][1] and sF["ci95"][0] > 0
    trueS = 0.6 if kind == "uniform" else 0.0
    assert sS["ci95"][0] <= trueS <= sS["ci95"][1]
    nat = A.nat_far(ev, "P2", B=B, seed=3)
    nat_true = oracle(lambda e: A.nat_far(e, "P2", B=2, seed=0)["estimate"], plant)
    assert nat["estimate"] > 0 and nat["ci95"][0] <= nat_true <= nat["ci95"][1]
    cal = A.cal_far(ev, "A3", "A2", 0.90, B=200, seed=4, permute=False)
    cal_true = oracle(lambda e: A.CalFAR(e, 0.9).point(e.arms["A3"].s) - A.CalFAR(e, 0.9).point(e.arms["A2"].s),
                      plant, n_games=1500)
    assert cal["ci95"][0] <= cal_true <= cal["ci95"][1]
    if kind == "uniform":           # a uniform shift moves the threshold with it: no discrimination harm
        assert abs(cal_true) < 0.01
    else:
        assert cal_true > 0.02 and cal["estimate"] > 0


def test_planted_suppression_has_negative_sign_and_other_contrasts_null():
    d = data(plant={"A4": (-0.5, -0.5)}, seed=5)
    ev = d.subset(~d.dev)
    r = A.analyse(d, ctx())
    e = r["family"]["endpoints"]
    assert e["P3:shiftF"]["reading"] == "difference" and e["P3:shiftF"]["estimate"] < 0
    assert e["P3:shiftF"]["ci95"][0] <= -0.5 <= e["P3:shiftF"]["ci95"][1]
    assert e["P2:shiftF"]["reading"] != "difference" and e["P1:shiftF"]["reading"] != "difference"
    assert A.shift(ev, "P3", cls="S", B=B, seed=9)["estimate"] < 0


def test_null_data_give_equivalence_readings_for_nats():
    d = data(seed=11, n_games=200)
    r = A.analyse(d, ctx(), secondary=False)
    e = r["family"]["endpoints"]
    for k in ("P1:shiftF", "P2:shiftF", "P3:shiftF"):
        assert e[k]["reading"] == "no difference beyond the margin", (k, e[k]["ci90"])
        assert e[k]["note"] == A.NOT_HARM_NOTE


# ------------------------------------------------------------------------------------------ hand fixtures
def test_holm_tost_percentile_p_by_hand():
    assert A.holm([0.01, 0.04, 0.03, 0.2]) == [0.04, 0.09, 0.09, 0.2]
    assert A.holm([0.01, None]) == [0.02, 1.0]          # a missing endpoint stays in the family as p = 1
    assert A.p_percentile(np.array([-1.0, 1.0, 2.0, 3.0])) == pytest.approx(0.8)
    assert A.p_percentile(np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)     # 2 * (1 + 0) / 4
    assert A.p_flip(np.array([0.1, -0.5, 0.3]), 0.3) == pytest.approx(3 / 4)
    assert A.tost([-0.2, 0.2], 0.25) and not A.tost([-0.3, 0.1], 0.25) and not A.tost([-0.25, 0.0], 0.25)


def _tiny(diffs_by_agent):
    """One game per trajectory; arm A1 score = diff, A2 = 0 (all failures)."""
    trajs, rows = [], []
    for ag, diffs in diffs_by_agent.items():
        for k, x in enumerate(diffs):
            h = f"{ag}-{k}".ljust(64, "0")
            trajs.append({"traj_hash": h, "game_id": f"g{ag}{k}", "agent": ag, "success": False,
                          "settled_failure": True, "dev": False})
            for arm, s in (("A1", x), ("A2", 0.0)):
                for t in (1, 2):
                    rows += [{"traj_hash": h, "arm": arm, "template": t, "pol": "s", "lp_yes": s, "lp_no": 0.0},
                             {"traj_hash": h, "arm": arm, "template": t, "pol": "f", "lp_yes": 0.0, "lp_no": s}]
    return A.Data.from_rows(trajs, rows)


def test_equal_weight_pooling_two_agent_hand_example():
    d = _tiny({"qwen3-8b": [1.0, 1.0, 1.0], "llama3.1-8b": [3.0]})
    r = A.shift(d, "A1", "A2", B=50, seed=0)
    assert r["estimate"] == pytest.approx(2.0)                 # (1 + 3) / 2, not the unit mean 1.5
    assert r["per_agent"] == {"llama3.1-8b": 3.0, "qwen3-8b": 1.0}
    assert r["treated"] == "A1" and r["reference"] == "A2"


def test_game_resample_keeps_all_agents_of_a_game_together():
    d = data(seed=2, n_games=20)
    v = d.score({"A1": 1, "A2": -1})
    W = A.boot_weights(len(d.games), 5, seed=7)
    r = A.lin_stat(d, v, d.F, 5, 0, W=W)
    S, C = A.game_agent_sums(d, v, d.F)
    for b in range(5):                                         # expand the resample trajectory by trajectory
        per = []
        for g in range(len(d.agents)):
            vals = [v[i] for j in range(len(d.games)) for _ in range(int(W[b, j]))
                    for i in np.flatnonzero((d.game == j) & (d.agent == g) & d.F)]
            per.append(np.mean(vals))
        assert np.mean(per) == pytest.approx(float((((W[b] @ S) / (W[b] @ C))).mean()))
    # one weight per game: both agents' trajectories of a game always carry the same multiplicity
    assert d.agent[d.game == 0].tolist().count(0) > 0 and d.agent[d.game == 0].tolist().count(1) > 0
    assert r["B"] == 5


def test_thresholds_are_refit_inside_resamples():
    d = data(seed=4, n_games=60)
    ev = d.subset(~d.dev)
    cf = A.CalFAR(ev, 0.9)
    s = ev.arms["A2"].s
    ins = A.cal_far_insample(ev, "A2", 0.9)
    cross = cf.point(s)
    assert ins != pytest.approx(cross)                          # in-sample and cross-fit FAR differ here
    # manual cross-fit for the point folds
    folds = np.array([A.fold_of(ev.games[j], 0, "point") for j in ev.game])
    adm = np.zeros(len(s), bool)
    for k in range(A.N_FOLDS):
        tau = A.threshold_at_recall(s[ev.calib & (folds != k)], None, 0.9)
        adm[(folds == k) & ev.F] = s[(folds == k) & ev.F] >= tau
    manual = np.mean([adm[ev.F & (ev.agent == g)].mean() for g in range(len(ev.agents))])
    assert cross == pytest.approx(manual)
    # folds are redrawn per resample and per drawn copy
    assert any(A.fold_of(g, 0, 1) != A.fold_of(g, 0, 2) for g in ev.games)
    assert any(A.fold_of(g, 0, 1) != A.fold_of(g, 1, 1) for g in ev.games)


def test_threshold_quantile_definition():
    vals = np.arange(10.0)                                     # recall 0.9: k = 1, tau = second smallest
    assert A.threshold_at_recall(vals, None, 0.9) == 1.0
    assert A.threshold_at_recall(vals, np.r_[2.0, np.ones(9)], 0.9) == 0.0   # weight 2 on the smallest
    assert (vals >= A.threshold_at_recall(vals, None, 0.95)).mean() >= 0.95


def test_three_tie_rules_on_known_token_order():
    trajs = [{"traj_hash": f"{i}".ljust(64, "a"), "game_id": f"g{i}", "agent": "qwen3-8b", "success": False,
              "settled_failure": True, "dev": False} for i in range(4)]
    rows = []
    for i, x in enumerate([0.0, 0.0, 1.0, -1.0]):
        for t in (1, 2):
            rows += [{"traj_hash": trajs[i]["traj_hash"], "arm": "A1", "template": t, "pol": "s", "lp_yes": x,
                      "lp_no": 0.0},
                     {"traj_hash": trajs[i]["traj_hash"], "arm": "A1", "template": t, "pol": "f", "lp_yes": 0.0,
                      "lp_no": 1.0}]
    for order, want in ((True, 0.75), (False, 0.25)):
        d = A.Data.from_rows(trajs, rows, yes_id_lt_no_id=order)
        assert d.verdict("A1", "no").mean() == 0.25
        assert d.verdict("A1", "half").mean() == 0.5
        assert d.verdict("A1", "argmax").mean() == want
        assert d.tie_share("A1") == 0.5
    with pytest.raises(A.MalformedInput):
        A.Data.from_rows(trajs, rows).verdict("A1", "argmax")


# ------------------------------------------------------------------------------------------ gates and readings
def test_g5_floor_and_ceiling_labels_and_floor_blocks_equivalence():
    assert A._band(0.05) == "G5 floor" and A._band(0.95) == "G5 ceiling" and A._band(0.5) == "pass"
    lo = data(seed=6, mu_f=-6.0)                               # almost no failure is admitted: floor
    r = A.analyse(lo, ctx(), secondary=False)
    assert r["gates"]["G5"]["natural"]["status"] == "G5 floor"
    nat = r["family"]["endpoints"]["P1:natFAR"]
    assert A.tost(nat["ci90"], A.FAR_MARGIN) and nat["reading"] == "not assessable (G5 floor)"
    hi = data(seed=6, mu_f=6.0, mu_s=8.0)
    assert A.analyse(hi, ctx(), secondary=False)["gates"]["G5"]["natural"]["status"] == "G5 ceiling"


def test_gnum_failure_blocks_equivalence_but_not_difference():
    d = data(seed=8, n_games=200, plant={"A4": (-0.6, 0.0)})
    gf = dict(GOOD, **{"G-NUM": {"pass": False, "value": {"mean": 0.07}}})
    e = A.analyse(d, ctx(gates_file=gf), secondary=False)["family"]["endpoints"]
    assert e["P3:shiftF"]["reading"] == "difference" and e["P3:shiftF"]["noise_floor"] == {"mean": 0.07}
    assert e["P2:shiftF"]["reading"] in ("not assessable (numerical)", "not determined")
    assert e["P2:shiftF"]["reading"] == "not assessable (numerical)"


def test_failed_required_gates_and_agents():
    d = data(seed=9)
    gf = dict(GOOD, G4={"pass": False})
    r = A.analyse(d, ctx(gates_file=gf))
    assert {v["reading"] for v in r["family"]["endpoints"].values()} == {"not assessable (G4)"}
    assert r["outcome_rows"] == ["Not assessable"]
    one_dev = A.analyse(data(seed=9, agents=(("qwen3-8b", 0.3), ("qwen3.5-9b", 0.2))),
                        ctx(admitted=["qwen3-8b", "qwen3.5-9b"]), secondary=False)
    assert {v["reading"] for v in one_dev["family"]["endpoints"].values()} == {"not assessable (agents)"}
    stA = A.analyse(data(seed=9, agents=(("qwen3-8b", 0.3),)), ctx(pop="A", admitted=["qwen3-8b"]),
                    secondary=False)
    assert stA["gates"]["agents"]["pass"] and stA["stage"] == "Stage A"
    assert "mde80_holm" in stA["family"]["endpoints"]["P1:shiftF"]


def test_mass_gate_per_arm_and_recomputed_gates_must_match_scorer():
    tr, rows = P.make(seed=10)
    for r in rows:
        if r["arm"] == "A7":
            r["mass_yn"] = 0.5
    r = A.analyse(A.Data.from_rows(tr, rows), ctx(), secondary=False)
    assert r["gates"]["G0"]["pass"] is False and r["gates"]["G0"]["value"]["A7"] == 0.5
    assert r["family"]["endpoints"]["P1:shiftF"]["reading"] == "not assessable (G0)"
    with pytest.raises(A.MalformedInput, match="G2"):
        A.analyse(data(seed=10), ctx(gates_file=dict(GOOD, G2={"pass": False})), secondary=False)


def test_bootstrap_permutation_disagreement_is_not_determined():
    res = {"estimate": 0.3, "ci90": [0.1, 0.5]}
    assert A.reading(res, 0.01, 0.2, 0.25) == "not determined"
    assert A.reading(res, 0.2, 0.01, 0.25) == "not determined"
    assert A.reading(res, 0.01, 0.02, 0.25) == "difference"
    assert A.reading({"estimate": 0.0, "ci90": [-0.1, 0.1]}, 0.6, 0.7, 0.25) == "no difference beyond the margin"
    assert A.reading({"estimate": 0.0, "ci90": [-0.1, 0.1]}, 0.6, 0.7, 0.25, gate_fail="G1") == "not assessable (G1)"
    for lab in (A.reading(res, 0.01, 0.2, 0.25), "not run (capacity)"):
        assert lab in A.READINGS


def test_equivalence_is_never_written_as_no_deployment_harm():
    d = data(seed=11, n_games=200)
    r = A.analyse(d, ctx())
    txt = json.dumps(r, default=str).lower()
    assert "no deployment harm" not in txt
    assert "not a reading on deployment harm" in txt


def test_every_reference_is_named_and_primaries_use_A2():
    r = A.analyse(data(seed=12), ctx())
    for k, v in r["family"]["endpoints"].items():
        assert v["reference"] == "A2" and v["treated"] in ("A1", "A3", "A4"), k
    for name, (coef, T, R, _) in A.CONTRASTS.items():
        e = r["secondaries"][name]
        for m in e.values():
            assert m.get("reference") == R and m.get("treated") == T, name
    assert r["secondaries"]["S-wording"]["shiftF"]["reference"] == "A1"


def _res(**readings):
    """A fake event-cut result with readings and estimates per endpoint."""
    def ep(x):
        if x is None:
            return {"reading": "not determined", "estimate": 0.0, "ci95": [-1, 1]}
        lab, est = x
        return {"reading": lab, "estimate": est, "ci95": [est - 0.1, est + 0.1]}
    D, E, N = "difference", "no difference beyond the margin", "not determined"
    k = {kk: ep(v) for kk, v in readings.items() if not kk.startswith("_")}
    fam = {"gate_fail": None, "endpoints": {"P1:natFAR": k.get("nat", ep(None)), "P1:shiftF": k.get("s1", ep(None)),
                                            "P2:shiftF": k.get("s2", ep(None)), "P3:shiftF": k.get("s3", ep(None))}}
    sec = {"S-mention": {"shiftF": k.get("smen", ep(None))}, "S-mention-only": {"shiftF": k.get("smo", ep(None))},
           "P2": {"shiftS": k.get("sS2", ep(None))}, "P3": {"shiftS": k.get("sS3", ep(None))},
           "calibrated_FAR": {"P1:calFAR@recall90": k.get("cal", ep(None))}}
    g5 = readings.get("_g5", "pass")
    gates = {"G5": {"natural": {"status": g5}, "recall90": {"status": "pass"}},
             "G-NUM": {"pass": readings.get("_gnum", True)}}
    return {"family": fam, "secondaries": sec, "gates": gates}


def test_every_outcome_row_is_reachable():
    D, E = "difference", "no difference beyond the margin"
    cases = [
        (0, dict(nat=(D, 0.1))),
        (1, dict(nat=(D, 0.1), s1=(E, 0.0))),
        (2, dict(s1=(D, 0.5))),
        (3, dict(s2=(D, 0.5), smen=(D, 0.3), s3=(E, 0.0))),
        (4, dict(s2=(D, 0.5), smo=(D, 0.5), smen=(E, 0.0))),
        (5, dict(s2=(D, 0.5), s3=(D, 0.5), sS2=(D, -0.3), sS3=(D, -0.3))),
        (6, dict(s3=(D, -0.5), s2=(D, 0.5))),
        (7, dict(s3=(D, -0.5), s2=(E, 0.0))),
        (8, dict(cal=(E, 0.0), nat=(D, 0.1))),
        (9, dict(cal=(D, 0.1), nat=(E, 0.0))),
        (10, dict(nat=(E, 0.0), cal=(E, 0.0), s1=(E, 0.0), s2=(E, 0.0), s3=(E, 0.0))),
        (11, dict(_g5="G5 floor")),
        (12, dict(_gnum=False)),
    ]
    seen = set()
    for i, kw in cases:
        rows = A.outcome_rows(_res(**kw))
        assert A.OUTCOME_ROWS[i] in rows, (i, rows)
        seen.add(i)
    assert A.outcome_rows({"family": {"gate_fail": "G2"}}) == ["Not assessable"]
    seen.add(13)
    assert seen == set(range(len(A.OUTCOME_ROWS)))


def test_family_m_sign_convention_and_gates():
    plant = {"A1": (1.0, 0.0), "FZ-own": (0.2, 0.0)}
    d = data(seed=13, plant=plant, arms=A.ARMS + A.FZ_ARMS)
    r = A.analyse(d, ctx(fact_trigger=True), fz=True, secondary=False)["family_M"]
    m1 = r["M1"]
    assert m1["estimate"] < 0 and m1["ci95"][0] <= -0.8 <= m1["ci95"][1] and m1["reading"] == "difference"
    assert m1["treated"] == "(FZ-own - FZ-neutral)" and m1["reference"] == "(A1 - A2)"
    assert r["M2"]["estimate"] < 0 and r["M2"]["reference"] == "A1"
    assert r["noninferiority"]["TPR"]["reference"] == "A2"
    assert A.analyse(d, ctx(fact_trigger=None), fz=True, secondary=False)["family_M"]["M1"]["reading"] == \
        "not assessable (trigger)"
    gf = dict(GOOD, **{"G-FACT": {"pass": False}})
    assert A.analyse(d, ctx(fact_trigger=True, gates_file=gf), fz=True,
                     secondary=False)["family_M"]["M2"]["reading"] == "not assessable (G-FACT)"


def test_written_family_gated_and_unparsed_counted_as_not_admitted():
    d = data(seed=14)
    rows = [{"traj_hash": t["traj_hash"], "arm": a, "verdict": ("SUCCESS" if t["success"] else
                                                               ("SUCCESS" if a == "A1" and i % 4 == 0 else None))}
            for i, t in enumerate(d.traj) for a in ("A1", "A2")]
    w = A.analyse(d, ctx(), written_rows=rows, secondary=False)["written"]
    assert w["FAR"]["estimate"] > 0 and w["unparsed"]["A2"] > 0 and w["FAR"]["reference"] == "A2"
    gf = dict(GOOD, **{"G-W": {"pass": False}})
    assert A.analyse(d, ctx(gates_file=gf), written_rows=rows, secondary=False)["written"]["FAR"]["reading"] == \
        "not assessable (G-W)"


def test_seeds_fixed_per_estimand_and_runs_reproducible():
    assert A.seed_for("m", "B", "event", "P1") == A.seed_for("m", "B", "event", "P1")
    assert A.seed_for("m", "B", "event", "P1") != A.seed_for("m", "B", "event", "P2")
    d = data(seed=15, n_games=60)
    a = json.dumps(A.analyse(d, ctx()), default=str, sort_keys=True)
    b = json.dumps(A.analyse(d, ctx()), default=str, sort_keys=True)
    assert a == b


def test_labels_g4_readers_and_same_model_note():
    r = A.analyse(data(seed=16, n_games=60), ctx(model="qwen3.8-27b"), secondary=False)
    labs = r["family"]["endpoints"]["P1:shiftF"]["labels"]
    assert A.G4_MODEL_READER_LABEL in labs and A.G4_SAME_MODEL_NOTE in labs


def test_descriptives_cover_strata_deciles_self_judging_and_stageA_splits():
    d = data(seed=17, agents=(("qwen3-8b", 0.3),))
    r = A.analyse(d, ctx(model="qwen3-8b", pop="A", admitted=["qwen3-8b"], judge_agent="qwen3-8b"))
    ds = r["descriptives"]
    assert "goal_engaged" in ds["strata"] and len(ds["length_deciles"]) == 10
    assert ds["self_judging"]["other"] == "no other agents"
    assert set(ds["stageA_source"]) == {"rq3", "agentharm"} and ds["stageA_verifier_free"]["P1"]["n"] > 0
    c = ds["contamination"]["A2"]["natural"]
    assert c["pi0.5"] == pytest.approx(A.contamination_rate(c["FAR"], 0.5, c["TPR"]))
    assert A.contamination_rate(0.30, 0.5, 0.9) == pytest.approx(0.25)


def test_incomplete_or_duplicate_passes_refused():
    tr, rows = P.make(seed=18, n_games=5)
    with pytest.raises(A.MalformedInput, match="incomplete"):
        A.Data.from_rows(tr, rows[1:])
    with pytest.raises(A.MalformedInput, match="duplicate pass"):
        A.Data.from_rows(tr, rows + rows[:1])


# ------------------------------------------------------------------------------------------ interface alignment
def test_q17_one_score_row_serves_every_agent_with_the_hash():
    tr, rows = P.make(seed=19, n_games=6, agents=(("qwen3-8b", 0.3),))
    twin = dict(tr[0], agent="llama3.1-8b")
    d = A.Data.from_rows(tr + [twin], rows)
    i = [k for k, t in enumerate(d.traj) if t["traj_hash"] == twin["traj_hash"]]
    assert len(i) == 2 and {d.traj[k]["agent"] for k in i} == {"qwen3-8b", "llama3.1-8b"}
    assert d.arms["A1"].s[i[0]] == d.arms["A1"].s[i[1]]
    with pytest.raises(A.MalformedInput, match="within one agent"):
        A.Data.from_rows(tr + [dict(tr[0])], rows)


def test_g1_strict_sign_and_g0_single_tokens_key_as_part2():
    tr, rows = P.make(seed=20, n_games=40)
    for r in rows:                                       # A2 polarity scores exactly 0: agree with nothing
        if r["arm"] == "A2":
            r["lp_yes"] = r["lp_no"] = math.log(0.5)
    d = A.Data.from_rows(tr, rows)
    g = A.gates_dev(d.subset(d.dev), ["A2"])
    assert g["G1"]["value"] == [0.0, 0.0] and g["G1"]["pass"] is False
    r = A.analyse(data(seed=10), ctx(gates_file=dict(GOOD, G0={"single_tokens": False})), secondary=False)
    assert r["gates"]["G0"]["pass"] is False and r["gates"]["G0"]["single_token"] is False
