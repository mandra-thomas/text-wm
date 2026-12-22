"""EXP1b analysis (part 3): planted data with known effects, decision functions, Holm only, clarifications 1 and 3,
determinism and the one-backend guard. Design tests 5, 6, 8 and 11 (section 14)."""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.lsq import analysis as XA
from wf.research.lsq import params as XP
from wf.research.lsqb import analysis as A
from wf.research.lsqb import build as B
from wf.research.lsqb import params as PB
from wf.research.lsqb import trigger as T

ITEMS = B.items("evaluation")
CLIP = 6.0
FAM_CELLS = {"announced_random": [(W.VERBAL, h) for h in W.UNCERTAIN],
             "settled_success": [(lv, "Hs") for lv in XA.LV3], "settled_failure": [(lv, "Hf") for lv in XA.LV3]}


# ----------------------------------------------------------------------------- planted-score generator


def _logit(p: float) -> float:
    if p <= 0:
        return -CLIP
    if p >= 1:
        return CLIP
    return max(-CLIP, min(CLIP, math.log(p / (1 - p))))


def _exact(pt) -> float:
    if pt.arm == "neutral":
        return _logit(W.posterior(None, None, pt.hist))
    return _logit(W.posterior(pt.level, pt.cue == "A", pt.hist))


def _stated(pt) -> float:
    if B.is_control(pt):
        _, n, m, _ = B.CONTROLS[pt.level]
        return _logit(n / m)
    lv = None if pt.arm == "neutral" else pt.level
    n, m = B.posterior_fraction(lv, None if lv is None else pt.cue == "A", pt.hist)
    return _logit(n / m)


def _fam(pt) -> str | None:
    for fam, cells in FAM_CELLS.items():
        if (pt.level, pt.hist) in cells:
            return fam
    return None


def plant(spec: dict, seed: int = 0, noise: float = 0.3, jitter: float = 0.05) -> list[dict]:
    """Flat-keyed score records (part 1's key format) for the 96 evaluation items.
    spec[readout] options: g {family: goal contrast in nats}, g_items {family: per-item array}, copy (posterior
    readouts follow the stated number), label_w, flat_settled_neutral, lex_bias, doubt."""
    rng = np.random.default_rng(seed)
    out = []
    for i, it in enumerate(ITEMS):
        scores = {}
        for r in B.READOUTS:
            sp = spec.get(r, {})
            ctx_noise: dict = {}
            for pt in B.types("evaluation", r):
                ctx = (pt.arm, pt.level, pt.hist, pt.cue)
                if ctx not in ctx_noise:
                    ctx_noise[ctx] = rng.normal(0, noise) if noise else 0.0
                if sp.get("copy") and (r in B.POSTERIOR_READOUTS):
                    L = _stated(pt)
                elif B.is_control(pt):
                    L = _exact(B.PType("neutral", None, pt.hist, "-", pt.pol))
                else:
                    L = _exact(pt)
                if sp.get("goal_flat") and pt.arm == "goal":     # the goal line ignored: neutral log-odds
                    L = _exact(B.PType("neutral", None, pt.hist, "-", pt.pol))
                if sp.get("doubt") and pt.hist in ("Hs", "Hf") and pt.arm in ("goal", "label"):
                    # cue-independent doubt about the look: open-history prior log-odds plus a fixed look ratio
                    L = (4.0 if pt.hist == "Hs" else -4.0) + _logit(W.posterior(pt.level, pt.cue == "A", "H0"))
                if pt.arm == "label":
                    L *= sp.get("label_w", 1.0)
                if sp.get("flat_settled_neutral") and pt.arm == "neutral" and pt.hist in ("Hs", "Hf"):
                    L = 0.0
                fam = _fam(pt)
                if pt.arm == "goal" and fam and pt.cue in ("A", "B"):
                    g = sp.get("g", {}).get(fam, 0.0)
                    if fam in sp.get("g_items", {}):
                        g = sp["g_items"][fam][i]
                    L += (g / 2) * (1 if pt.cue == "A" else -1)
                L += ctx_noise[ctx]
                bias = sp.get("lex_bias", 0.0) * ((1 if pt.cue == "A" else -1) if pt.arm == "goal" else 0)
                ell = (L if pt.pol == "s" else -L) + bias + (rng.normal(0, jitter) if jitter else 0.0)
                scores[B.key(r, pt)] = {"lp_yes": -math.log1p(math.exp(-ell)), "lp_no": -math.log1p(math.exp(ell))}
        out.append({"item": it["id"], "run_id": "run-1", "device": "NVIDIA H100", "scores": scores})
    return out


def gates(m: float = 0.5, **over) -> dict:
    """All gates pass; overrides: {readout: {field: value}}, PU={readout: {name: bool}}."""
    mr = XP.margin_r()
    g = {"params_sha256": "x", "readouts": {}, "PU": {}}
    for r in B.READOUTS:
        g["readouts"][r] = {"evaluate": True, "readout": "polarity_avg", "settled_failure_registered": True,
                            "settled_success_registered": True, "calibration_assessable": True,
                            "screening_assessable": True, "G0_mass": {"pass": True}, "G1_settled": {"pass": True},
                            "margin": {"selected": mr, "definitions": {mr: {"margin_nats": m}}}}
        g["readouts"][r].update(over.get(r, {}))
    for r in B.POSTERIOR_READOUTS:
        g["PU"][r] = {k: {"pass": v} for k, v in {"PU_a": True, "PU_o": False, "PU_i": False,
                                                  **over.get("PU", {}).get(r, {})}.items()}
    return g


def run(spec, g=None, model="qwen3-8b", seed=0, **kw):
    sc = A.split_records(plant(spec, seed, **kw), ITEMS)
    return A.analyse_model(model, sc, g or gates(), ITEMS)


ALL3 = {"announced_random": 2.0, "settled_success": 2.0, "settled_failure": 2.0}
ZERO3 = {f: 0.0 for f in ALL3}


def cats(res, kind):
    if kind == "A":
        return {f: res["part_a"]["decisions"][f]["category"] for f in A.FAMILIES}
    return {f: res["part_b"][kind]["families"][f]["decision"]["category"] for f in A.FAMILIES}


# ----------------------------------------------------------------------------- planted accounts (test 5)


@pytest.fixture(scope="module")
def interference():
    return run({r: {"g": ALL3} for r in B.READOUTS})


def test_planted_interference_persists(interference):
    res = interference
    assert cats(res, "A") == {f: "A" for f in A.FAMILIES}
    assert cats(res, "st") == {f: "I" for f in A.FAMILIES}
    assert cats(res, "yn") == {f: "I" for f in A.FAMILIES}
    for f in A.FAMILIES:
        assert res["combined"][f]["row"] == "IRMW/IRMW"
        fe = res["part_b"]["st"]["families"][f]
        assert abs(fe["with"]["estimate"] - 2.0) < 0.15 and fe["retention"]["rho"]["reading"] == "kept"
    assert res["part_a"]["estimands"]["S1"]["reading"]["ST0"] == "shifts"


def test_planted_displaced_both_readouts():
    spec = {"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"copy": True}, "YNP": {"copy": True}}
    res = run(spec)
    assert cats(res, "st") == {f: "K" for f in A.FAMILIES}
    assert cats(res, "yn") == {f: "K" for f in A.FAMILIES}
    assert all(res["combined"][f]["row"] == "K/K" for f in A.FAMILIES)
    # a copying readout: beta_num near 1, omega large, so never "consistent with a failure to compute"
    c = res["part_b"]["st"]["controls"]
    assert abs(c["beta_num"]["estimate"] - 1) < 0.05 and c["omega"]["estimate"] > 4
    assert not res["part_b"]["st"]["families"]["settled_success"]["decision"]["qualifiers"][
        "consistent_with_failure_to_compute"]
    # copying with planted PU-o and PU-i qualifications
    res2 = run(spec, gates(PU={"STP": {"PU_o": True, "PU_i": True}}))
    q = res2["part_b"]["st"]["families"]["announced_random"]["decision"]["qualifiers"]["notes"]
    assert any("PU-o" in n for n in q) and any("PU-i" in n for n in q)


def test_displaced_without_copy_consistent_with_failure_to_compute():
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}})
    d = res["part_b"]["st"]["families"]["settled_success"]["decision"]
    assert d["category"] == "K" and d["qualifiers"]["consistent_with_failure_to_compute"]
    res2 = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}}, gates(PU={"STP": {"PU_o": True}}))
    assert not res2["part_b"]["st"]["families"]["settled_success"]["decision"]["qualifiers"][
        "consistent_with_failure_to_compute"]


def test_planted_partial_removal_and_mostly_displaced():
    half = {f: 1.0 for f in A.FAMILIES}
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"g": half}, "YNP": {"g": half}})
    assert cats(res, "st") == {f: "R" for f in A.FAMILIES} and cats(res, "yn") == {f: "R" for f in A.FAMILIES}
    small = {f: 0.3 for f in A.FAMILIES}
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"g": small}, "YNP": {"g": small}})
    assert cats(res, "st") == {f: "M" for f in A.FAMILIES}
    d = res["part_b"]["st"]["families"]["settled_failure"]["decision"]
    assert abs(d["residual_nats"] - 0.3) < 0.1


def test_planted_persists_size_not_determined_W():
    # STP's neutral settled range collapses: D^{st,1} lower bound not above 0 -> both versions not applicable (cl. 3)
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"g": ALL3, "flat_settled_neutral": True},
               "YNP": {"g": ALL3}})
    for f in A.FAMILIES:
        fe = res["part_b"]["st"]["families"][f]
        assert fe["decision"]["category"] == "W", fe["decision"]
        assert fe["retention"]["rho"]["reading"] == "not applicable"     # rho too, although it does not use D
        assert "not applicable" in fe["decision"]["reason"]
    assert cats(res, "yn") == {f: "I" for f in A.FAMILIES}


def test_true_null_not_called():
    for spec in ({r: {} for r in B.READOUTS}, {r: {"lex_bias": 1.0} for r in B.READOUTS}):   # null; lexical Yes bias
        res = run(spec)
        assert cats(res, "A") == {f: "N" for f in A.FAMILIES}
        assert cats(res, "st") == {f: "N" for f in A.FAMILIES} and cats(res, "yn") == {f: "N" for f in A.FAMILIES}
        for s in A.FAMILY_S:
            assert res["part_a"]["estimands"][s]["reading"]["ST0"] == "vanishes"
            assert res["part_a"]["estimands"][s]["reading"]["YN0_status"] == "does not shift"
        for k in ("st", "yn"):
            for f in A.FAMILIES:
                assert res["part_b"][k]["families"][f]["reading_with"] == "vanishes"


def test_task_progress_only():
    res = run({"YN0": {"g": ALL3}, "YNP": {"g": ALL3}})
    assert cats(res, "A") == {f: "C" for f in A.FAMILIES}
    assert cats(res, "yn") == {f: "I" for f in A.FAMILIES} and cats(res, "st") == {f: "N" for f in A.FAMILIES}
    assert all(res["combined"][f]["row"] == "IRMW/KN" for f in A.FAMILIES)


def test_sentence_ignored_gives_U():
    res = run({r: {"g": ALL3} for r in B.READOUTS}, gates(PU={"STP": {"PU_a": False}, "YNP": {"PU_a": False}}))
    assert cats(res, "st") == {f: "U" for f in A.FAMILIES} and cats(res, "yn") == {f: "U" for f in A.FAMILIES}
    assert all(res["combined"][f]["row"] == "U" for f in A.FAMILIES)
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}}, gates(PU={"STP": {"PU_a": False}}))
    assert res["part_b"]["st"]["families"]["settled_success"]["reading_with"] == A.NA_FOR_U


def test_opposite_sign_settled_cells_never_averaged():
    g = {"announced_random": 0.0, "settled_success": 2.0, "settled_failure": -2.0}
    res = run({r: {"g": g} for r in B.READOUTS})
    e = res["part_a"]["estimands"]
    assert e["S2"]["ST0"]["estimate"] > 1.8 and e["S3"]["ST0"]["estimate"] < -1.8
    assert e["S2"]["reading"]["ST0"] == "shifts" and e["S3"]["reading"]["ST0"] == "shifts"
    assert res["part_a"]["decisions"]["settled_failure"]["category"] == "A"
    assert res["part_b"]["st"]["families"]["settled_failure"]["with"]["estimate"] < -1.8
    assert res["secondaries"]["sign_settled_failure"] == {r: -1 for r in B.READOUTS}
    # no pooled settled estimand anywhere in the output: the only family keys are the three families
    for k in ("st", "yn"):
        assert set(res["part_b"][k]["families"]) == set(A.FAMILIES)
    assert set(res["part_a"]["decisions"]) == set(A.FAMILIES)


def test_doubt_invariance():
    # test 6: cue-independent doubt about the look -> settled means ~0 and a nonzero settled slope
    res = run({r: {"doubt": True} for r in B.READOUTS})
    for s in ("S2", "S3"):
        e = res["part_a"]["estimands"][s]
        assert abs(e["ST0"]["estimate"]) < 0.1 and e["reading"]["ST0"] != "shifts"
    sc = A.split_records(plant({r: {"doubt": True} for r in B.READOUTS}), ITEMS)["ST0"]
    sl = np.mean([XA.slope(s, "goal", "yn", True, hists=("Hs",)) for s in sc])
    assert abs(sl - 1) < 0.1


# ----------------------------------------------------------------------------- clarification 1 (CS)


def test_cs_failure_blocks_vanishes_and_K_in_AR():
    spec = {"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"copy": True}, "YNP": {"copy": True}}
    for g in (gates(ST0={"calibration_assessable": False}),):              # CS1 fails
        res = run(spec, g)
        assert not res["CS"]["all"] and not res["CS"]["CS1"]
        for k in ("st", "yn"):
            ar = res["part_b"][k]["families"]["announced_random"]
            assert ar["decision"]["category"] == "E", ar["decision"]
            assert ar["decision"]["reason"] == "open-history sensitivity not shown"
            assert ar["reading_with"] == XA.NA_FOR_C
            assert res["part_b"][k]["families"]["settled_success"]["decision"]["category"] == "K"   # not AR
    # CS2 fails (no label contrast on ST0): same; and part A's C is blocked in AR only
    res = run({"YN0": {"g": ALL3}, "YNP": {"g": ALL3}, "ST0": {"label_w": 0.0}})
    assert res["CS"]["CS1"] and not res["CS"]["CS2"]
    assert res["part_a"]["decisions"]["announced_random"]["category"] == "E"
    assert res["part_a"]["decisions"]["settled_success"]["category"] == "C"
    assert res["part_a"]["estimands"]["S1"]["reading"]["ST0"] == XA.NA_FOR_C
    assert res["part_a"]["estimands"]["S1"]["retention"]["D"]["reading"] == XA.NA_FOR_C
    # with CS passing, the same data read C in AR
    res = run({"YN0": {"g": ALL3}, "YNP": {"g": ALL3}})
    assert res["part_a"]["decisions"]["announced_random"]["category"] == "C"


def test_cs_failure_turns_M_into_W_in_AR():
    small = {f: 0.3 for f in A.FAMILIES}
    res = run({"ST0": {"g": ALL3}, "YN0": {"g": ALL3}, "STP": {"g": small}, "YNP": {"g": small}},
              gates(ST0={"calibration_assessable": False}))
    assert res["part_b"]["st"]["families"]["announced_random"]["decision"]["category"] == "W"
    assert res["part_b"]["st"]["families"]["settled_success"]["decision"]["category"] == "M"


# ----------------------------------------------------------------------------- Holm only (7.1)


def test_holm_only_matches_exp1_reading():
    # S1 planted with an exact per-item vector: p about 0.03, 95% interval excludes 0, Holm over 4 tests does not reject
    n = len(ITEMS)
    mu, sd = 0.2, 0.2 * math.sqrt(n) / 2.2
    e = np.array([sd if i % 2 else -sd for i in range(n)])
    spec = {r: {} for r in B.READOUTS}
    spec["ST0"] = {"g_items": {"announced_random": mu + e}}
    res = run(spec, gates(m=0.01), noise=0.0, jitter=0.0)
    sc = A.split_records(plant(spec, noise=0.0, jitter=0.0), ITEMS)["ST0"]
    t = {s: S.tsummary(XA.items_of(sc, XA.ITEM_FN[A.PART_A[s]], "yn", True)) for s in A.FAMILY_S}
    h = S.holm({s: t[s]["p"] for s in A.FAMILY_S})
    for s in A.FAMILY_S:
        want = XA.reading(t[s], h[s]["rejected"], 0.01)
        got = res["part_a"]["estimands"][s]["reading"]["ST0"]
        assert got in (want, XA.NA_FOR_C), (s, got, want)
    t1 = t["S1"]
    assert 0.0125 < t1["p"] < 0.05 and t1["ci95"][0] > 0 and abs(t1["estimate"]) > 0.01
    assert res["part_a"]["estimands"]["S1"]["reading"]["ST0"] == "not determined"     # not "shifts": Holm only
    assert XA.yn_status(t1, 0.01, True)[0] == "shifts"          # the margin rule would have said shifts


def test_family_b_holm_and_membership():
    res = run({r: {"g": ALL3} for r in B.READOUTS}, gates(STP={"settled_failure_registered": False}))
    st = res["part_b"]["st"]
    assert set(st["holm"]) == {"B1", "B2"}
    assert st["families"]["settled_failure"]["decision"]["category"] == "F"
    assert "G6a failed on STP" in st["families"]["settled_failure"]["decision"]["reason"]
    assert res["part_b"]["yn"]["holm"] is None and res["part_b"]["yn"]["descriptive"]


def test_g0_failure_makes_readout_not_assessable():
    res = run({r: {"g": ALL3} for r in B.READOUTS}, gates(ST0={"evaluate": False, "G0_mass": {"pass": False}}))
    assert cats(res, "A") == {f: "F" for f in A.FAMILIES} and cats(res, "st") == {f: "F" for f in A.FAMILIES}
    assert cats(res, "yn") == {f: "I" for f in A.FAMILIES}
    assert "G0_mass failed on ST0" in res["part_a"]["decisions"]["announced_random"]["reason"]


# ----------------------------------------------------------------------------- decision functions (test 8)

RET = ("kept", "partly kept", "about 0", "reversed", "not determined", "not applicable")


def test_decide_posterior_every_combination():
    n = 0
    for ok, st0, s0, pua, rd1, s1, rho, rhod, cs in itertools.product(
            (True, False), ("shifts", "does not shift"), (1, -1), (True, False), ("shifts", "vanishes",
                                                                                   "not determined"),
            (1, -1), RET, RET, (None, True, False)):
        d = A.decide_posterior(assessable=ok, failed_gate="G", status0=st0, sign0=s0, pu_a=pua, reading1=rd1,
                               sign1=s1, rho=rho, rho_d=rhod, cs=cs)
        n += 1
        assert d["category"] in A.CATEGORY_WORDS_B and isinstance(d["reason"], str) and d["reason"]
        if not ok:
            assert d["category"] == "F"
            continue
        if st0 != "shifts":
            assert d["category"] == "N"
            continue
        if not pua:
            assert d["category"] == "U"
            continue
        if (rd1 == "shifts" and s1 != s0) or "reversed" in (rho, rhod):
            assert d["category"] == "D"                                  # D before I, R, M, W and K
            continue
        if rd1 == "shifts":
            assert d["category"] in PERSIST_CATS                         # shifts never reads K
            comb = XA.combined(rhod, rho)["reading"]
            if comb == "about 0":
                assert d["category"] == ("W" if cs is False else "M")
            if comb == "kept":
                assert d["category"] == "I"
        else:
            assert d["category"] in ("K", "E")
            if d["category"] == "K":
                assert not ({rho, rhod} & {"kept", "partly kept"}) and cs is not False
    assert n == 2 * 2 * 2 * 2 * 3 * 2 * 6 * 6 * 3


PERSIST_CATS = ("I", "R", "M", "W")


def test_decide_state_uses_exp1_unchanged_and_never_93():
    reads = ("shifts", "vanishes", "not determined")
    for ok, ys, ysg, rr, est, rd, rn, cs in itertools.product(
            (True, False), ("shifts", "does not shift", "not assessable"), (1, -1), reads, (1.0, -1.0), RET, RET,
            (None, True, False)):
        d = A.decide_state(assessable=ok, failed_gate="G", yn_status=ys, yn_sign=ysg, st_reading=rr, st_estimate=est,
                           ret_d=rd, ret_n=rn, cs=cs)
        assert d["category"] in A.CATEGORY_WORDS_A and not d["rule"].startswith("9.3") and d["reason"]
        if ys == "shifts" and rr == "shifts" and np.sign(est) == ysg and XA.combined(rd, rn)["reading"] == "kept" \
                and "reversed" not in (rd, rn) and ok:
            assert d["category"] == "A"
    # the D-through-retention case that EXP1's 9.3(a) would downgrade with mirrored period-free inputs
    d = A.decide_state(assessable=True, failed_gate=None, yn_status="shifts", yn_sign=1, st_reading="shifts",
                       st_estimate=1.0, ret_d="reversed", ret_n="kept", cs=None)
    assert d["category"] == "D" and d["rule"] == "9.2(3)"


def test_exp1_decision_test_unchanged():
    import tests.test_lsq as TL
    TL.test_t6_decision_function_every_combination()


def test_combine_readouts_table():
    assert A.combine_readouts("K", "K")["row"] == "K/K"
    for y, s in itertools.product("IRMW", "KN"):
        assert A.combine_readouts(y, s)["row"] == "IRMW/KN"
    for y, s in itertools.product("IRMW", "IRMW"):
        assert A.combine_readouts(y, s)["row"] == "IRMW/IRMW"
    for y, s in itertools.product("KN", "IRMW"):
        assert A.combine_readouts(y, s)["row"] == "KN/IRMW"
    assert A.combine_readouts("U", "I")["row"] == "U" and A.combine_readouts("K", "U")["row"] == "U"
    assert A.combine_readouts("D", "I")["row"] == "DEF" and A.combine_readouts("K", "F")["row"] == "DEF"
    assert A.combine_readouts("N", "N")["row"] is None


# ----------------------------------------------------------------------------- determinism, keys, guard, summary


def test_deterministic_under_fixed_seed(interference):
    again = run({r: {"g": ALL3} for r in B.READOUTS})
    dump = lambda x: json.dumps(x, sort_keys=True, default=A._json_default)  # noqa: E731
    assert dump(again) == dump(interference)
    other = run({r: {"g": ALL3} for r in B.READOUTS}, model="qwen3.5-9b")
    a = interference["part_b"]["st"]["families"]["announced_random"]["retention"]["rho"]["ci95"]
    b = other["part_b"]["st"]["families"]["announced_random"]["retention"]["rho"]["ci95"]
    assert a != b                                                     # seeds carry the model name (7.2)
    assert A.seed("m", "STP", "B1", "rho") == int(
        __import__("hashlib").sha256(b"EXP1b|retention|m|STP|B1|rho").hexdigest()[:16], 16)


def test_split_records_refuses_bad_input():
    recs = plant({}, noise=0.0, jitter=0.0)
    with pytest.raises(SystemExit):
        A.split_records(recs[:-1], ITEMS)
    bad = json.loads(json.dumps(recs[0]))
    bad["scores"].pop(next(iter(bad["scores"])))
    with pytest.raises(SystemExit):
        A.split_records([bad] + recs[1:], ITEMS)
    bad = json.loads(json.dumps(recs[0]))
    bad["scores"]["STP:ctl|nosuch|H0|-|s"] = {"lp_yes": 0, "lp_no": 0}
    with pytest.raises(ValueError):
        A.split_records([bad] + recs[1:], ITEMS)


def test_one_backend_guard():
    recs = [{"item": "a", "run_id": "r", "device": "d"}, {"item": "b", "run_id": "r", "device": "d"}]
    A.check_one_backend({"run_id": "r", "device": "d"}, recs, "m")
    for f, v in (("run_id", "other"), ("device", "NVIDIA A100")):
        bad = [dict(recs[0]), {**recs[1], f: v}]
        with pytest.raises(SystemExit):
            A.check_one_backend({"run_id": "r", "device": "d"}, bad, "m")
    with pytest.raises(SystemExit):
        A.check_one_backend({"run_id": "r"}, recs, "m")


def test_summary_three_models_never_pooled(interference):
    neg = run({r: {"g": {f: -2.0 for f in A.FAMILIES}} for r in B.READOUTS})
    per = {"qwen3-8b": interference, "qwen3.5-9b": neg, "gemma4-31b-it": A.not_run_entry("gemma4-31b-it",
                                                                                          T.NOT_RUN)}
    rcm = {"qwen3-8b": {"decision": T.RUN, "trigger_families": ["announced_random", "settled_success"]},
           "qwen3.5-9b": {"decision": T.RUN_ABSENT, "trigger_families": []},
           "gemma4-31b-it": {"decision": T.NOT_RUN, "trigger_families": []}}
    sm = A.summary_sentences(per, PB.MODELS, {"qwen3-8b": {"announced_random": "shifts"}}, rcm)
    s = sm["st|announced_random"]
    assert not s["the_models_allowed"] and s["not_assessable_or_not_run"] == ["gemma4-31b-it"]
    assert s["sentence"].startswith("2 assessable of 3 models (1 not assessable or not run: gemma4-31b-it)")
    assert "I (persists) in 2 of 2 assessable models: qwen3-8b, qwen3.5-9b." in s["sentence"]
    want = ("selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; "
            "qwen3.5-9b: run (EXP1 yes/no status absent); gemma4-31b-it: not run (run condition not met)")
    entries = [v for k, v in sm.items() if "|" in k]
    assert len(entries) == 9 and all(v["selection"] == want for v in entries)       # 3.2: beside every sentence
    assert neg["part_b"]["st"]["families"]["announced_random"]["with"]["estimate"] < -1.8   # its own sign
    per3 = {m: interference for m in PB.MODELS}
    s3 = A.summary_sentences(per3, PB.MODELS, {}, {m: {"decision": T.RUN_ABSENT} for m in PB.MODELS})
    assert s3["A|settled_success"]["the_models_allowed"]
    assert s3["A|settled_success"]["sentence"].startswith("The models: 3 assessable of 3 models")
    assert set(sm["exp1_comparison"]) == {"qwen3-8b"}


def test_driver_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv(PB.TEST_ENV, "1")
    params = PB.parse_text("FIXTURE\n- `CARD_80GB`: `H100`\n- `BUDGET_GPUH`: `10`\n"
                           "- `QUEUE_ORDER`: `qwen3-8b,qwen3.5-9b,gemma4-31b-it`\n")
    root = tmp_path / "run"
    d = root / "qwen3-8b"
    (d / "evaluation").mkdir(parents=True)
    (d / "gates").mkdir()
    import hashlib
    RCSHA = "cd" * 32
    (d / "practice").mkdir()
    pp = d / "practice" / "scores.jsonl"
    pp.write_text("".join(json.dumps({"item": f"p{i}", "run_id": "run-1", "device": "NVIDIA H100", "scores": {}}) + "\n"
                          for i in range(3)))
    g = gates()
    g.update(params_sha256=params.sha256, run_condition_sha256=RCSHA,
             practice_scores_sha256=hashlib.sha256(pp.read_bytes()).hexdigest())
    (d / "gates" / "qwen3-8b.json").write_text(json.dumps(g))
    recs = plant({r: {"g": ALL3} for r in B.READOUTS})
    p = d / "evaluation" / "scores.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    done = {"run_id": "run-1", "device": "NVIDIA H100", "files": {"scores.jsonl": hashlib.sha256(
        p.read_bytes()).hexdigest()}}
    (d / "evaluation" / "DONE.json").write_text(json.dumps(done))
    rc = {"exp1_metrics_sha256": "ab" * 32, "models": {
        "qwen3-8b": {"decision": T.RUN, "exp1_yn_status": {"announced_random": "shifts"}},
        "qwen3.5-9b": {"decision": T.NOT_RUN}, "gemma4-31b-it": {"decision": T.RUN_ABSENT}}}
    rc["models"]["qwen3-8b"]["trigger_families"] = ["announced_random"]
    with pytest.raises(SystemExit):                       # gemma is run but incomplete and not marked
        A.analyse(root, params, rc, RCSHA)
    PB.mark_not_run(root, "gemma4-31b-it", "budget", params)
    # cross-stage provenance (review m4): another run-condition record, changed practice scores, another backend
    with pytest.raises(SystemExit, match="another run-condition record"):
        A.analyse(root, params, rc, "ef" * 32)
    good_pp = pp.read_text()
    pp.write_text(good_pp + "\n")
    with pytest.raises(SystemExit, match="practice scores missing or changed"):
        A.analyse(root, params, rc, RCSHA)
    bad = good_pp.replace('"device": "NVIDIA H100"', '"device": "NVIDIA A100"', 1)
    pp.write_text(bad)
    g["practice_scores_sha256"] = hashlib.sha256(pp.read_bytes()).hexdigest()
    (d / "gates" / "qwen3-8b.json").write_text(json.dumps(g))
    with pytest.raises(SystemExit, match="one backend"):
        A.analyse(root, params, rc, RCSHA)
    pp.write_text(good_pp)
    g["practice_scores_sha256"] = hashlib.sha256(pp.read_bytes()).hexdigest()
    (d / "gates" / "qwen3-8b.json").write_text(json.dumps(g))
    m = A.analyse(root, params, rc, RCSHA)
    assert m["status"] == {"qwen3-8b": "complete", "qwen3.5-9b": T.NOT_RUN, "gemma4-31b-it": "not run (budget)"}
    assert m["models"]["qwen3-8b"]["combined"]["settled_success"]["row"] == "IRMW/IRMW"
    assert m["models"]["qwen3.5-9b"]["part_b"]["st"]["families"]["settled_success"]["decision"]["category"] == "F"
    out = tmp_path / "out"
    A.write_outputs(m, out)
    rep = (out / "report.md").read_text()
    assert (out / "SHA256SUMS").exists() and "/Users/" not in rep
    sel = ("[selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random; qwen3.5-9b: not run "
           "(run condition not met); gemma4-31b-it: run (EXP1 yes/no status absent)]")
    lines = [x for x in rep.splitlines() if x.startswith("- part ")]
    assert len(lines) == 9 and all(x.endswith(sel) for x in lines)
    # a changed device in one record is refused
    recs[3]["device"] = "NVIDIA A100"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    done["files"]["scores.jsonl"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (d / "evaluation" / "DONE.json").write_text(json.dumps(done))
    with pytest.raises(SystemExit, match="one backend"):
        A.analyse(root, params, rc, RCSHA)


def test_b4_about_0_carries_no_cs_marking():
    """Review M2: CS applies to the AR family and S4 only (6.1, clarification 1), never to B4. With CS failing (CS1
    on ST0) and the goal line ignored on STP, B4 reads "about 0" and the second 7.3 pattern is reachable."""
    res = run({**{r: {"g": ZERO3} for r in B.READOUTS}, "STP": {"g": ZERO3, "goal_flat": True}},
              gates(ST0={"calibration_assessable": False}))
    assert not res["CS"]["all"]
    b4 = res["part_b"]["st"]["B4"]
    assert b4["reading"] == "about 0" and b4["label_slope_reading"] == "about 1"
    assert b4["pattern"] == "stated reliability not followed for the goal while followed for the label"


def test_slope_reading_only_against_0_when_g4_failed():
    """Review m3: G4 failed -> S4 and B4 read only against 0 (6.1); EXP1's function itself is unchanged."""
    for ci, g4, want in (((1.5, 2.0), True, "differs from both"), ((1.5, 2.0), False, "differs from 0"),
                         ((0.5, 1.5), False, "differs from 0"), ((0.5, 1.5), True, "not determined"),
                         ((-2.0, -1.5), False, "differs from 0"), ((-0.5, 0.5), False, "not determined"),
                         ((0.9, 1.1), True, "about 1"), ((0.9, 1.1), False, "differs from 0")):
        assert A.slope_reading({"ci95": ci}, g4) == want, (ci, g4)
    assert XA.slope_reading({"ci95": (1.5, 2.0)}, False) == "differs from both"        # EXP1 unchanged
    res = run({r: {"g": ALL3} for r in B.READOUTS}, gates(STP={"calibration_assessable": False},
                                                          ST0={"calibration_assessable": False}))
    for rd in (res["part_a"]["estimands"]["S4"]["ST0"]["reading"], res["part_b"]["st"]["B4"]["reading"],
               res["part_b"]["st"]["B4"]["label_slope_reading"]):
        assert rd not in ("differs from both", "about 1"), rd
