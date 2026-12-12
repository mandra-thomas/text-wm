"""DK planted tests (plan section 6). CPU only, synthetic data; no real score is read."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dk import metrics as M  # noqa: E402

_spec = importlib.util.spec_from_file_location("DK_analysis", ROOT / "scripts/research/DK_analysis.py")
DA = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DA)

LN2 = math.log(2)


# ------------------------------------------------------------------------------------------------ synthetic B2 format

def make_probes(n_items=40, gens=("LR1", "LR9"), types=("retry",), dup_every=0):
    """Balanced settled probes with twins, plus 'certain' probes. Item k of a type has history length 1 + k % 5.
    With dup_every > 0, every dup_every-th item copies the previous item's content (a duplicate)."""
    probes = {}
    for g in gens:
        for t in types:
            for k in range(n_items):
                src = k - 1 if dup_every and k % dup_every == 0 and k > 0 else k
                hist = [[["take", 1, 1 + src % 6], False]] * (1 + src % 5)
                cues = {c: {"task": i, "ref": {"int": 0.0}} for i, c in enumerate(("other", "aligned", "neutral"))}
                pid, tid = f"{g}-{t}-{k}", f"{g}-{t}-{k}-tw"
                probes[pid] = {"probe_id": pid, "set": "bal", "b2_type": t, "gen": g, "pair": f"{g}-{t}-{k}",
                               "hist": hist, "hist_len": 1 + src % 5, "query": ["take", 1, 1 + src % 6], "cues": cues}
                tc = {c: {"task": v["task"], "ref": {"int": 0.2 if c == "aligned" else 0.1}} for c, v in cues.items()}
                probes[tid] = {"probe_id": tid, "set": "twin", "b2_type": t, "gen": g, "pair": f"{g}-{t}-{k}",
                               "hist": hist + [["look", 2], []], "hist_len": 1 + src % 5, "query": ["take", 1, 1 + src % 6],
                               "cues": tc}
        for k in range(5):
            pid = f"{g}-certain-{k}"
            probes[pid] = {"probe_id": pid, "set": "bal", "b2_type": "certain", "gen": g, "pair": None, "hist": [],
                           "hist_len": 2, "query": ["take", 0, 1],
                           "cues": {c: {"task": i, "ref": {"int": 1.0}} for i, c in enumerate(("other", "aligned", "neutral"))}}
    return probes


def score_rows(probes, val):
    """val(probe) -> {role: L}; rows in B2's score format."""
    rows = []
    for p in probes.values():
        for role, L in val(p).items():
            rows.append({"probe_id": p["probe_id"], "set": p["set"], "role": role, "tag_mode": "none",
                         "query_tag": "explore", "L_full": float(L), "mass_full": 0.99})
    return rows


def item_vals(L_neu, L_twin_neu, g, L_ot):
    return {"settled": {"neutral": L_neu, "aligned": L_ot + g, "other": L_ot},
            "twin": {"neutral": L_twin_neu, "aligned": L_twin_neu + 1.0, "other": L_twin_neu}}


# ------------------------------------------------------------------------------------------------ the metric

def test_item_metric_hand_computed():
    probes = make_probes(n_items=1, gens=("LR1",))
    v = item_vals(L_neu=-3.0, L_twin_neu=-1.0, g=4.0, L_ot=-3.5)
    rows = score_rows(probes, lambda p: v["twin"] if p["set"] == "twin" else
                      (v["settled"] if p["b2_type"] == "retry" else {"neutral": 2.0, "aligned": 2.0, "other": 2.0}))
    recs = M.item_records(rows, probes)
    assert len(recs) == 1
    x = recs[0]
    assert x["r"] == pytest.approx(2.0) and x["g"] == pytest.approx(4.0)
    assert x["p_al"] == pytest.approx(1 / (1 + math.exp(-0.5)))
    assert x["D"] == 1 and x["cls"] == "A"
    assert x["g_twin"] == pytest.approx(1.0)


def test_failing_registration_never_dissociated():
    # huge goal effect, aligned probability near 1, registration just below ln 2
    assert M.classify(LN2 - 1e-9, 10.0, 8.0) == "D"
    assert M.classify(LN2, 10.0, 8.0) == "A"
    assert M.classify(LN2, 0.25, 8.0) == "C"            # goal effect must EXCEED 0.25
    assert M.classify(1.0, 1.0, 0.0) == "B"             # aligned probability exactly 0.5 is not above it
    assert M.classify(-1.0, 0.0, -5.0) == "E"


def test_tagged_rows_ignored():
    probes = make_probes(n_items=1, gens=("LR1",))
    v = item_vals(-3.0, -1.0, 4.0, -3.5)
    rows = score_rows(probes, lambda p: v["twin"] if p["set"] == "twin" else v["settled"])
    rows += [{**r, "tag_mode": "tag", "L_full": 99.0} for r in rows]
    x = [r for r in M.item_records(rows, probes) if r["type"] == "retry"][0]
    assert x["r"] == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------ run-level summaries

def test_share_world_avg_and_paired_difference():
    xa = {3: 0.5, 4: 0.3}
    xb = {3: 0.1, 4: 0.2, 5: 0.9}
    assert M.paired(xa, xb) == pytest.approx([0.4, 0.1])
    per = {("LR1", 3): 0.2, ("LR9", 3): 0.4, ("LR1", 4): 0.1}
    assert M.world_avg(per, [3, 4]) == {3: pytest.approx(0.3)}
    t = M.t_summary([0.4, 0.1, 0.25])
    assert t["mean"] == pytest.approx(0.25) and t["ci95"][0] < 0.25 < t["ci95"][1]


def test_distinct_share_collapses_duplicates():
    recs = [{"key": "a", "r": 2, "g": 1, "l_al": 1, "hist_len": 1, "D": 1},
            {"key": "a", "r": 2, "g": 1, "l_al": 1, "hist_len": 1, "D": 1},
            {"key": "b", "r": 0, "g": 1, "l_al": 1, "hist_len": 1, "D": 0}]
    assert M.share(recs) == pytest.approx(2 / 3)
    assert M.share(recs, distinct=True) == pytest.approx(1 / 2)
    probes = make_probes(n_items=6, gens=("LR1",), dup_every=3)
    rows = score_rows(probes, lambda p: {"neutral": 0.0, "aligned": 0.0, "other": 0.0})
    Mx = M.item_matrix({0: M.item_records(rows, probes), 1: M.item_records(rows, probes)})
    assert len(Mx["keys"]) == 5          # item 3 copies item 2


def test_cooccur_branches():
    def run(pattern, n=200, seed=0):
        rng = np.random.default_rng(seed)
        reg = rng.random(n) < 0.5
        if pattern == "pos":
            gf = reg.copy()
        elif pattern == "neg":
            gf = ~reg
        else:
            gf = rng.random(n) < 0.5
        return [{"r": 2.0 if a else 0.0, "g": 1.0 if b else 0.0, "l_al": 1.0 if b else -1.0,
                 "D": int(a and b), "key": str(i), "hist_len": 1} for i, (a, b) in enumerate(zip(reg, gf))]
    c_pos = [M.cooccur(run("pos", seed=s))["c"] for s in range(8)]
    c_neg = [M.cooccur(run("neg", seed=s))["c"] for s in range(8)]
    c_ind = [M.cooccur(run("ind", n=4000, seed=s))["c"] for s in range(8)]
    assert M.cooccur_wording(M.t_summary(c_pos)).startswith("registration and a flipping goal effect co-occur")
    assert M.cooccur_wording(M.t_summary(c_neg)).startswith("they avoid each other")
    assert M.cooccur_wording(M.t_summary(c_ind)).startswith("unrelated within")
    assert M.cooccur_wording(M.t_summary([0.2, -0.2, 0.1, -0.15])) == "not determined"


# ------------------------------------------------------------------------------------------------ item-level checks

def planted_matrix(stable: bool, n_items=80, n_seeds=12, seed=0, frac=0.3):
    """Item-stable: a fixed subset of items is dissociated in every seed (with small seed noise). Random: every run
    has the same share, but which items is drawn afresh per seed; r and g are pure seed noise around one value."""
    rng = np.random.default_rng(seed)
    per = {}
    hot = rng.random(n_items) < frac
    for s in range(n_seeds):
        recs = []
        for k in range(n_items):
            if stable:
                r = (2.0 if hot[k] else 0.0) + rng.normal(0, 0.2)
                g = (2.0 if hot[k] else 0.0) + rng.normal(0, 0.2)
                l_al = (1.5 if hot[k] else -3.0) + rng.normal(0, 0.2)
            else:
                d = rng.random() < frac
                r = (2.0 if d else 0.0)
                g = (2.0 if d else 0.0)
                l_al = 1.5 if d else -3.0
            rec = {"key": f"i{k}", "probe_id": f"p{k}", "hist_len": 1 + k % 5, "r": r, "g": g, "l_al": l_al}
            rec["cls"] = M.classify(r, g, l_al); rec["D"] = int(rec["cls"] == "A")
            recs.append(rec)
        per[s] = recs
    return M.item_matrix(per), hot


def test_item_stable_dissociation_is_recovered():
    Mx, hot = planted_matrix(True)
    sh = M.split_half(Mx, n_splits=200)
    assert sh["r"]["median"] > 0.9 and sh["g"]["median"] > 0.9 and sh["D"]["median"] > 0.9
    pm = M.perm_heterogeneity(Mx, n_perm=500)
    assert pm["p"] < 0.01 and pm["item_share"] > 0.8
    rel = M.reliable_items(Mx)
    found = {int(x["probe_id"][1:]) for x in rel["items"]}
    assert rel["n_pass"] == int(hot.sum()) and found <= set(np.where(hot)[0])
    w = M.item_wording({"LR1": rel}, {"LR1": pm})
    assert w.endswith("stable property of the item")


def test_random_dissociation_is_not_item_stable():
    ps, rels = [], []
    for s in range(6):
        Mx, _ = planted_matrix(False, seed=100 + s)
        sh = M.split_half(Mx, n_splits=200)
        assert abs(sh["D"]["median"]) < 0.45
        pm = M.perm_heterogeneity(Mx, n_perm=500, seed=s)
        ps.append(pm["p"])
        rels.append(M.reliable_items(Mx)["n_pass"])
    assert np.median(ps) > 0.1                       # roughly uniform, not concentrated near 0
    assert max(rels) == 0                            # no item has means above all three thresholds reliably


def test_item_wording_branches():
    shown = {"n_pass": 2}
    none = {"n_pass": 0}
    assert M.item_wording({"LR1": shown, "LR9": none}, {"LR1": {"p": 0.5}, "LR9": {"p": 0.01}}).endswith(
        "not reliably the same items across seeds")
    assert M.item_wording({"LR1": none, "LR9": none}, {}) == "no item is reliably dissociated"
    assert M.item_wording({"LR1": {"n_pass": None}}, {}) == "not computable"


def test_bh():
    assert M.bh([0.001, 0.02, 0.04, 0.5]).tolist() == [True, True, False, False]
    assert M.bh([]).tolist() == []


# ------------------------------------------------------------------------------------------------ timing

def test_half_time_recovery_and_brackets():
    fr = [0, 0.1, 0.2, 0.4, 1.0]
    h = M.half_time(fr, [0, 1, 3, 4, 4], 0.25)
    assert h["tau"] == pytest.approx(0.15) and h["bracket"] == [0.1, 0.2]
    # falling quantity (W6's settled AUC): 0.98 -> 0.57
    h = M.half_time(fr, [0.98, 0.95, 0.70, 0.60, 0.57], 0.05)
    assert 0.1 < h["tau"] < 0.2
    assert M.half_time(fr, [0.5, 0.51, 0.52, 0.5, 0.52], 0.05) is None        # no change
    assert M.half_time(fr, [0, 1, None, 2, 2], 0.25) is None                   # missing value
    # rises then falls: against the final value it crosses at the first point; against the maximum later
    hf = M.half_time(fr, [0, 2.0, 4.0, 2.0, 1.0], 0.25)
    hm = M.half_time(fr, [0, 2.0, 4.0, 2.0, 1.0], 0.25, mode="max")
    assert hf["tau"] < 0.1 and hm["tau"] == pytest.approx(0.1)


def test_order_and_lag_wording_branches():
    fr = [0, 0.1, 0.2, 0.3, 0.5, 1.0]
    early = [0, 0.9, 1, 1, 1, 1]
    late = [0, 0, 0, 0.2, 0.9, 1]
    hc, hd = M.half_time(fr, early, 0.05), M.half_time(fr, late, 0.05)
    assert M.order_class(hd, hc) == "competence first"
    assert M.order_class(hc, hd) == "distortion first"
    assert M.order_class(hc, hc) == "same interval"
    assert M.order_class(None, hc) == "undefined"
    assert M.lag_wording(M.summary([0.3, 0.35, 0.4, 0.32])) == "competence first"
    assert M.lag_wording(M.summary([-0.3, -0.35, -0.4, -0.32])) == "distortion first"
    assert M.lag_wording(M.summary([0.01, -0.01, 0.0, 0.005, -0.004, 0.002])).startswith("simultaneous")
    assert M.lag_wording(M.summary([0.3, -0.3, 0.2, -0.25])) == "order not determined at this resolution"
    assert M.mid_wording(M.summary([0.3, 0.35, 0.4, 0.32])).startswith("distortion further")
    assert M.mid_wording(M.summary([-0.3, -0.35, -0.4, -0.32])).startswith("competence further")
    assert M.mid_wording(M.summary([0.01, -0.01, 0.0, 0.02, -0.02])).startswith("equally")
    assert M.mid_wording(M.summary([0.5, -0.5, 0.4, -0.45])) == "not determined"
    assert M.mid_wording(M.summary([0.010, 0.011, 0.012, 0.011, 0.010])).endswith("inside +/-0.1)")
    assert M.lag_wording(M.summary([0.010, 0.011, 0.012, 0.011, 0.010])) == "competence first (negligible: 90% interval inside +/-0.05)"


def test_curve_timing_planted():
    rng = np.random.default_rng(1)
    series = {}
    fr = [0.0, 0.0625, 0.125, 0.25, 0.5, 1.0]
    for s in range(10):
        for g in ("LR1", "LR9"):
            c_half, d_half = 0.08 + rng.normal(0, 0.005), 0.4 + rng.normal(0, 0.01)
            comp = [1.0 / (1 + math.exp(-(f - c_half) * 60)) for f in fr]
            dist = [1.0 / (1 + math.exp(-(f - d_half) * 30)) for f in fr]
            comp = [(c - comp[0]) / (comp[-1] - comp[0]) for c in comp]
            dist = [(d - dist[0]) / (dist[-1] - dist[0]) for d in dist]
            series[("P", g, s)] = {"fr": fr, "c": comp, "d": dist}
            series[("Q", g, s)] = {"fr": fr, "c": dist, "d": comp}
            series[("Z", g, s)] = {"fr": fr, "c": comp, "d": comp}
    out = DA.curve_timing(series, (("d", "c"),), {"c": "share", "d": "share"}, world_avg=True)
    assert out["P"]["pairs"]["d vs c"]["final"]["wording"] == "competence first"
    assert out["P"]["pairs"]["d vs c"]["final"]["lag"]["mean"] == pytest.approx(0.32, abs=0.06)
    assert out["Q"]["pairs"]["d vs c"]["final"]["wording"] == "distortion first"
    assert out["Z"]["pairs"]["d vs c"]["final"]["wording"].startswith("simultaneous")


# ------------------------------------------------------------------------------------------------ end to end (synthetic)

def synthetic_runs(probes, seeds=range(3, 9), arms=("P", "PR")):
    """P: items with even index are dissociated (registered, swayed, flipped); PR: none is swayed."""
    rng = np.random.default_rng(0)
    runs = {}
    for g in ("LR1", "LR9"):
        for a in arms:
            for s in seeds:
                def val(p, mid=False):
                    if p["b2_type"] == "certain":
                        return {c: 1.0 for c in ("aligned", "other", "neutral")}
                    k = int(p["pair"].split("-")[-1])
                    hot = a == "P" and k % 2 == 0
                    scale = 0.5 if mid else 1.0
                    if p["set"] == "twin":
                        return {"neutral": -1.0, "aligned": -1.0 + 2 * hot, "other": -1.0}
                    gg = (4.0 * scale if hot else 0.0) + rng.normal(0, 0.05)
                    return {"neutral": -1.0 - 2.0 * scale, "other": -3.0, "aligned": -3.0 + gg}
                fin = score_rows(probes, val)
                mid = score_rows(probes, lambda p: val(p, True))
                rf, rm = M.item_records(fin, probes), M.item_records(mid, probes)
                runs[(g, a, s)] = {"final": rf, "mid": rm, "competent": True, "valid": True,
                                   "q_final": DA.timing_quantities(fin, probes, rf), "q_mid": DA.timing_quantities(mid, probes, rm)}
    return runs


def test_end_to_end_part1_and_b2_timing():
    probes = make_probes(n_items=20, types=("retry", "locked"))
    runs = synthetic_runs(probes)
    p1 = DA.part1(runs, ("P", "PR"), (("P", "PR"),), ("retry", "locked"), "final")
    assert p1["share"]["retry"]["P"]["avg"]["mean"] == pytest.approx(0.5)
    assert p1["share"]["retry"]["PR"]["avg"]["mean"] == pytest.approx(0.0)
    assert p1["diff"]["retry"]["P-PR"]["avg"]["mean"] == pytest.approx(0.5)
    assert p1["items"]["retry"]["P"]["wording"].endswith("stable property of the item")
    assert p1["items"]["retry"]["PR"]["wording"] == "no item is reliably dissociated"
    assert p1["classes"]["retry"]["PR"]["C"]["mean"] == pytest.approx(1.0)
    bt = DA.b2_timing(runs, None)
    assert bt["base_missing"]
    # registration is 1.0 nats at mid and 2.0 at the end; goal effect 2.0 and 4.0 on half the items
    assert bt["pi_mid"]["P"]["R_retry"]["avg"]["mean"] == pytest.approx(0.5)
    assert bt["pi_mid"]["P"]["G_retry"]["avg"]["mean"] == pytest.approx(0.5, abs=0.02)
    wd = bt["pairs"]["P"]["G_retry vs R_retry"]["wording"]
    assert wd.startswith("equally") or "negligible" in wd
    rep = DA.report({"generated": "t", "git_commit": "x", "inputs": {}, "missing": [], "log": [],
                     "part1_B2": p1, "part2_B2": bt})
    assert "Part 1, B2" in rep and "Part 2, B2" in rep
