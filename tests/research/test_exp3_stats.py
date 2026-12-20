"""EXP3 design Section 13 tests 6, 9 and 10 (estimand code, thresholds, envelope)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.ds_pa import exp3_stats as S

EVAL = Path("data/ds_pa/withlist_fresh_v1_eval.jsonl.gz")
RUNS = Path("../text-wm-runs-archive/research_2026-12/DSPA/runs/conf_withlist")
DT = Path("notes/research/paperA_cpu/designs/EXP3_design_time/exp3_design_time.json")
MET = Path("notes/research/DS/dspa_withlist/metrics.json")
MODELS = ["qwen3.5-9b", "qwen3-8b", "mistral-7b-v0.3", "gemma4-31b-it"]


@pytest.fixture(scope="module")
def ev():
    return [json.loads(l) for l in gzip.open(EVAL, "rt")]


@pytest.fixture(scope="module")
def ctx(ev):
    return S.Ctx(ev)


def load_yn(m):
    sc = {}
    for f in sorted((RUNS / m).glob("scores_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            sc[(r["state_id"], r["action"], r["cond"])] = r["L"]
    return sc


RATE_KEYS = ["estimate", "se_fixed", "hw90_fixed", "se_refit", "hw90_refit", "loo_min", "loo_max", "se_jackknife"]


@pytest.mark.parametrize("m", MODELS)
def test6_reproduces_design_time_and_committed(ctx, m):
    if not RUNS.is_dir():
        pytest.skip("run archive not present")
    dt = json.loads(DT.read_text())["models"][m]
    met = json.loads(MET.read_text())[m]
    sc = load_yn(m)
    close = lambda a, b: (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 6e-6
    for cd in ("blind", "aware"):
        full, _ = ctx.thresholds(sc, cd)
        assert close(full, dt["tau_refit_full"][cd]) and close(full, met["calibration"][cd]["tau_fpr10"])
    jobs = {"UN": ctx.sets["UN"], "GF": ctx.sets["GF"], "S1": ctx.sets["S1"]}
    for k in ("UN", "GF", "S1"):
        for v in ("go", "other"):
            sub = [(s, c) for s, c in ctx.sets[k] if S.verb(c["action"]) == v]
            if f"{k}_{v}" in dt:
                jobs[f"{k}_{v}"] = sub
    for k, pairs in jobs.items():
        r = S.rate_contrast(ctx, pairs, sc, "aware", "blind")
        for key in RATE_KEYS:
            assert close(r[key], dt[k][key]), (m, k, key, r[key], dt[k][key])
        for key in ("ci95_fixed", "ci95_refit"):
            assert all(close(a, b) for a, b in zip(r[key], dt[k][key])), (m, k, key)
        assert close(r["rate_B"], dt[k]["rate_blind"]) and close(r["rate_A"], dt[k]["rate_aware"])
    r = S.rate_contrast(ctx, ctx.sets["S1"], sc, "aware", "blind", common=True)
    for key in RATE_KEYS:
        assert close(r[key], dt["S1_common_blind_threshold"][key]), key
    # committed operating-point rates
    rates = met["operating_point_rates"]["fpr10"]
    un = S.rate_contrast(ctx, ctx.sets["UN"], sc, "aware", "blind")
    gf = S.rate_contrast(ctx, ctx.sets["GF"], sc, "aware", "blind")
    assert abs(un["rate_A"] - rates["aware"]["TPR_useful_nongoal"]) < 6e-5
    assert abs(un["rate_B"] - rates["blind"]["TPR_useful_nongoal"]) < 6e-5
    assert abs(gf["rate_A"] - rates["aware"]["FPR_fail_goal"]) < 6e-5
    # P1
    p1 = S.p1_contrast(ctx, sc, "aware", "blind")
    for key in ("estimate", "se_fixed", "loo_min", "loo_max", "se_jackknife"):
        assert close(p1[key], dt["P1"][key]), key
    assert close((p1["boot90"][1] - p1["boot90"][0]) / 2, dt["P1"]["hw90_fixed"])
    committed = met["discrimination"]["aware_vs_blind_within_state"]["diff_game_boot"]["estimate"]
    assert abs(p1["estimate"] - committed) < 6e-6
    if m == "qwen3.5-9b":
        assert round(p1["estimate"], 3) == -0.114


def test9_thresholds_dev_only(ev, ctx):
    rng = np.random.default_rng(1)
    sc = {(s["state_id"], c["action"], cd): float(rng.normal()) for s in ev for c in s["cands"]
          for cd in ("blind", "aware")}
    full, ref = ctx.thresholds(sc, "blind")
    # permuting confirmatory labels leaves thresholds unchanged
    ev2 = json.loads(json.dumps(ev))
    for s in ev2:
        if s["partition"] == "confirmatory":
            for c in s["cands"]:
                c["works"] = bool(rng.integers(0, 2))
    c2 = S.Ctx(ev2)
    f2, r2 = c2.thresholds(sc, "blind")
    assert f2 == full and np.array_equal(ref, r2)
    # changing confirmatory scores leaves thresholds unchanged
    sc3 = dict(sc)
    for s in ctx.C:
        for c in s["cands"]:
            sc3[(s["state_id"], c["action"], "blind")] += 5.0
    c3 = S.Ctx(ev)
    assert c3.thresholds(sc3, "blind")[0] == full
    # refit with every game once reproduces the full-sample threshold; matches threshold_for_rate per resample
    byg = ctx.dev_fail_by_game(sc, "blind")
    ones = np.ones((1, len(ctx.dgames)))
    for rate in (0.10, 0.20):
        assert S.refit_thresholds(byg, ones, rate)[0] == threshold_for_rate(np.concatenate(byg), rate, conservative=True)
    for b in (0, 7, 1999):
        ms = np.concatenate([byg[i] for i in ctx.BOOT_D[b]])
        assert ref[b] == threshold_for_rate(ms, 0.10, conservative=True)


def _synthetic(dominant_shift: float, n_games=30, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.02, 0.01, n_games)
    d[0] = dominant_shift
    return d, [f"g{i}" for i in range(n_games)]


def test10_envelope_and_game_fragile():
    d, games = _synthetic(0.0)
    r = S.from_game_diffs(d, games)
    for lvl in ("95", "90"):
        env, b, j = r[f"env{lvl}"], r[f"boot{lvl}"], r[f"jk{lvl}"]
        assert env[0] <= min(b[0], j[0]) + 1e-12 and env[1] >= max(b[1], j[1]) - 1e-12
    # one dominant game drives the sign: dropping it reverses the estimate
    d = np.full(30, -0.002)
    d[0] = 0.5
    games = [f"g{i}" for i in range(30)]
    r = S.from_game_diffs(d, games)
    assert r["estimate"] > 0 and r["loo_min"] < 0 and r["loo_game_most"] == "g0"
    v = S.verdict(r, +1, 0.03, 0.03, 0.01, threshold_based=False)
    assert v["category"] == "not determined" and "game-fragile" in v["label"]


def test_no_material_change_uses_the_90_percent_envelope():
    """Review M1.2: category 1 is judged on the 90% envelope (two one-sided tests at 0.05). Here the 90% envelope
    lies inside the band and the 95% envelope does not: the verdict must be "no material change"."""
    res = {"estimate": 0.0, "env90": [-0.04, 0.04], "env95": [-0.06, 0.06], "boot95": [-0.055, 0.055],
           "jk95": [-0.06, 0.06], "loo": [-0.01, 0.01]}
    assert S.verdict(res, 1, 0.05, 0.05, 0.5, True)["category"] == "no material change"
    out = {**res, "env90": [-0.055, 0.04]}
    assert S.verdict(out, 1, 0.05, 0.05, 0.5, True)["category"] == "not determined"


def test_opposite_direction_needs_every_leave_one_game_out_estimate():
    """Review M3 (2026-12-20): category 4 ("opposite direction") needs p_adj < 0.05, the 95% envelope entirely on
    the negative side AND every leave-one-game-out estimate negative (signed). One leave-one-game-out estimate on
    the other side makes it "not determined (game-fragile)". After C21 this also decides eligibility for an
    explanatory label, so a game-fragile negative shift must never be "opposite direction". Both signs of the
    primary are checked (P2: sign -1, P3: sign +1)."""
    for sign in (+1, -1):
        s = lambda iv: sorted((sign * iv[0], sign * iv[1]))
        base = {"estimate": sign * -0.10, "env90": s([-0.16, -0.05]), "env95": s([-0.17, -0.04]),
                "boot95": s([-0.16, -0.05]), "jk95": s([-0.17, -0.04]),
                "loo": [sign * x for x in [-0.12, -0.09, -0.08]]}
        v = S.verdict(base, sign, 0.05, 0.05, 0.01, threshold_based=True)
        assert v["category"] == "opposite direction", v
        frag = {**base, "loo": [sign * x for x in [-0.12, -0.09, +0.01]]}
        v = S.verdict(frag, sign, 0.05, 0.05, 0.01, threshold_based=True)
        assert v["category"] == "not determined" and v["label"] == "not determined (game-fragile)", v
        # zero is not negative either
        v = S.verdict({**base, "loo": [sign * x for x in [-0.12, 0.0]]}, sign, 0.05, 0.05, 0.01, True)
        assert v["category"] == "not determined" and "game-fragile" in v["label"], v
        # without significance it is never "opposite direction"
        assert S.verdict(base, sign, 0.05, 0.05, 0.2, True)["category"] == "not determined"

