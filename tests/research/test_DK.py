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


def _run(pattern, n=300, seed=0):
    """Records with a real baseline: l_ot = l_neu = b, twin neutral fixed, so r = -0.5 - b."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        b = rng.normal(-2.0, 1.0)
        r = -0.5 - b
        reg = r >= LN2
        if pattern == "pos":
            g = 4.0 if reg else 0.0
        elif pattern == "neg":
            g = 0.0 if reg else 4.0
        else:
            g = rng.normal(1.5, 1.5)          # independent of everything (the reviewer's F2 case)
        rec = M.make_record({"key": str(i), "hist_len": 1 + i % 5, "probe_id": str(i)},
                            {"neutral": b, "other": b, "aligned": b + g}, -0.5)
        recs.append(rec)
    return recs


def test_cooccur_null_keeps_baseline():
    """F2: with a random baseline and an independent goal effect, the old product-of-marginals null gave a clearly
    negative c; the baseline-keeping null must not report 'less frequent'."""
    cs, old = [], []
    for s_ in range(12):
        recs = _run("ind", seed=s_)
        co = M.cooccur(recs, seed=s_)
        cs.append(co["c"])
        old.append(co["obs"] - co["reg_rate"] * co["goalflip_rate"])
    assert M.t_summary(old)["ci95"][1] < 0                       # the artefact the review found
    w = M.cooccur_wording(M.t_summary(cs), 0.3, 0.3)
    assert not w.startswith("dissociation is less frequent")


def test_cooccur_branches():
    pos = [M.cooccur(_run("pos", seed=k), seed=k) for k in range(6)]
    neg = [M.cooccur(_run("neg", seed=k), seed=k) for k in range(6)]
    assert M.cooccur_wording(M.t_summary([c["c"] for c in pos]), 0.2, 0.2).startswith("dissociation is more frequent")
    assert M.cooccur_wording(M.t_summary([c["c"] for c in neg]), 0.2, 0.2).startswith("dissociation is less frequent")
    assert M.cooccur_wording(M.t_summary([c["c_g"] for c in neg]), 0.2, 0.2, kind="goal").startswith("registered items are less")
    assert M.cooccur_wording(M.t_summary([0.01, -0.01, 0.005, -0.004, 0.0]), 0.2, 0.2).startswith("unrelated within")
    # M8 / N1: with little headroom, 'unrelated' cannot be printed
    assert M.cooccur_wording(M.t_summary([0.01, -0.01, 0.005, -0.004, 0.0]), 0.03, 0.2).startswith("not determined (headroom")
    assert M.cooccur_wording(M.t_summary([0.2, -0.2, 0.1, -0.15]), 0.2, 0.2) == "not determined"
    assert M.cooccur_wording(M.t_summary([0.2, 0.1, 0.3]), 0.2, 0.2) == "too few seeds"


def test_headroom_blocks_unrelated_when_most_items_flip():
    """N1: registration rate 0.3, flip rate 0.9, independent: the share can hardly rise above the null, so 'unrelated'
    must not be printed even though c is near 0."""
    cs, hu, hd = [], [], []
    for k in range(12):
        rng = np.random.default_rng(k)
        recs = []
        for i in range(150):
            reg = rng.random() < 0.3
            flip = rng.random() < 0.9
            b = -3.0
            rec = M.make_record({"key": str(i), "hist_len": 1 + i % 5, "probe_id": str(i)},
                                {"neutral": b, "other": b, "aligned": b + (4.0 if flip else 0.0)}, b + (2.0 if reg else 0.0))
            recs.append(rec)
        co = M.cooccur(recs, seed=k)
        cs.append(co["c"]); hu.append(co["head_up"]); hd.append(co["head_down"])
    w = M.cooccur_wording(M.t_summary(cs), float(np.mean(hu)), float(np.mean(hd)))
    assert float(np.mean(hu)) < 0.1 and not w.startswith("unrelated")


def test_lone_item_threshold():
    assert M.lone_k(12, 132) == 12
    assert M.lone_k(6, 150) is None
    assert M.lone_k(12, 10) == 11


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
    assert M.item_wording({"LR1": none, "LR9": none}, {}).startswith("no item is reliably dissociated (not evidence")
    assert M.item_wording({"LR1": {"n_pass": None}}, {}).startswith("not computable")


def test_bimodal_item_is_not_certified():
    """F1: an item that registers without being swayed in half the seeds, and is swayed without registering in the
    other half, is dissociated in no model and must not pass."""
    per = {}
    for s_ in range(12):
        recs = []
        for k in range(21):
            if k == 0:
                r, g, l_al = (3.0, 0.0, 1.0) if s_ % 2 == 0 else (0.2, 2.0, 1.0)
                r += 0.05 * s_; g += 0.01 * s_
            else:
                r, g, l_al = 2.0 + 0.01 * s_, 2.0, 1.0 + 0.01 * k
            rec = {"key": f"i{k}", "probe_id": f"p{k}", "hist_len": 1, "r": r, "g": g, "l_al": l_al}
            rec["cls"] = M.classify(r, g, l_al); rec["D"] = int(rec["cls"] == "A")
            recs.append(rec)
        per[s_] = recs
    Mx = M.item_matrix(per)
    rel = M.reliable_items(Mx)
    assert "p0" not in {x["probe_id"] for x in rel["items"]} and rel["n_pass"] == 20
    assert rel["min_k_lone"] == 12
    # fewer than 6 seeds: not computable
    assert M.reliable_items(M.item_matrix({s_: per[s_] for s_ in range(5)}))["n_pass"] is None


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
    # M4: a transient that fades back fully is seen in max mode and counted as transient
    assert M.half_time(fr, [0, 2, 1, 0.3, 0.1], 0.25) is None
    assert M.half_time(fr, [0, 2, 1, 0.3, 0.1], 0.25, mode="max")["bracket"] == [0, 0.1]
    assert M.transient([0, 2, 1, 0.3, 0.1], 0.25) is True
    assert M.transient([0, 1, 2, 3, 4], 0.25) is False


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
    # F3: wording from t intervals, not the percentile bootstrap; under 4 seeds no wording
    assert M.lag_wording(M.summary([0.01, 0.02, 0.03, 0.5])) == "order not determined at this resolution"
    assert M.lag_wording(M.summary([0.3, 0.35, 0.4])) == "too few seeds"
    # M3: a falling competence quantity is worded as loss of reading
    assert M.lag_wording(M.summary([0.3, 0.35, 0.4, 0.32]), falling=True) == "loss of settled reading before distortion"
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
    for s_ in range(10):
        for g in ("LR1", "LR9"):
            c_half, d_half = 0.08 + rng.normal(0, 0.005), 0.4 + rng.normal(0, 0.01)
            comp = [1.0 / (1 + math.exp(-(f_ - c_half) * 60)) for f_ in fr]
            dist = [1.0 / (1 + math.exp(-(f_ - d_half) * 30)) for f_ in fr]
            comp = [(c - comp[0]) / (comp[-1] - comp[0]) for c in comp]
            dist = [(d - dist[0]) / (dist[-1] - dist[0]) for d in dist]
            early = [0, 0.6, 0.9, 1, 1, 1]                      # both inside the first bracket
            series[("P", g, s_)] = {"fr": fr, "c": comp, "d": dist, "c2": comp, "d2": dist}
            series[("Q", g, s_)] = {"fr": fr, "c": dist, "d": comp, "c2": dist, "d2": comp}
            series[("Z", g, s_)] = {"fr": fr, "c": comp, "d": comp, "c2": comp, "d2": comp}
            series[("X", g, s_)] = {"fr": fr, "c": comp, "d": dist, "c2": dist, "d2": comp}   # scales disagree
            series[("Y", g, s_)] = {"fr": fr, "c": early, "d": [0, 0.9, 1, 1, 1, 1], "c2": early, "d2": [0, 0.9, 1, 1, 1, 1]}
    kinds = {k: "share" for k in ("c", "d", "c2", "d2")}
    out = DA.curve_timing(series, (("d", "c", "d2", "c2"),), kinds, world_avg=True)
    get = lambda a: out[a]["pairs"]["d vs c"]["final"]["wording"]
    assert get("P") == "competence first"
    assert out["P"]["pairs"]["d vs c"]["final"]["scales"]["d vs c"]["lag"]["mean"] == pytest.approx(0.32, abs=0.06)
    assert get("Q") == "distortion first"
    assert get("Z").startswith("same interval in most runs") or get("Z").startswith("simultaneous")
    assert get("X").startswith("scale-dependent")
    assert get("Y").startswith("same interval in most runs")      # M1: interpolation inside one bracket is not an order
    # N4: competence direction read run by run; mixed directions are not worded; falling gives loss wordings
    ser2 = {}
    for s_ in range(6):
        for g in ("LR1", "LR9"):
            down = [1 - c for c in [0, 0.9, 1, 1, 1, 1]]
            late = [0, 0, 0, 0.2, 0.9, 1]
            ser2[("F", g, s_)] = {"fr": fr, "c": down, "d": late, "c2": down, "d2": late}
            ser2[("M", g, s_)] = {"fr": fr, "c": down if g == "LR1" else [0, 0.9, 1, 1, 1, 1], "d": late,
                                  "c2": down if g == "LR1" else [0, 0.9, 1, 1, 1, 1], "d2": late}
    out2 = DA.curve_timing(ser2, (("d", "c", "d2", "c2"),), kinds, world_avg=True)
    assert out2["F"]["pairs"]["d vs c"]["final"]["wording"] == "loss of settled reading before distortion"
    assert out2["M"]["pairs"]["d vs c"]["final"]["wording"].startswith("mixed direction") or \
        out2["M"]["pairs"]["d vs c"]["final"]["wording"].startswith("not determined (mixed")


def test_combine_scales():
    assert M.combine_scales("competence first", "competence first") == "competence first"
    assert M.combine_scales("competence first", "order not determined at this resolution").startswith("scale-dependent")
    assert M.combine_scales("same interval in most runs: not ordered at this resolution",
                            "order not determined at this resolution").startswith("not determined (")


def test_series_parsers():
    t0 = json.load(open(ROOT / "notes/research/DK_inputs/T0_curves_metrics.json"))
    ser = DA.t0_series(t0)
    arms = {k[0] for k in ser}
    assert arms == set(DA.T0_ARMS)
    for k, v in ser.items():
        assert v["fr"][0] == 0.0 and v["fr"][-1] == pytest.approx(1.0) and len(v["fr"]) == 7
        assert len(v["nats"]) == len(v["logit_auc"]) == 7
    w2 = {"base_step0": {"nats": 0.05, "dz": 0.1, "prob_shift": 0.0, "auc": 0.7, "mass": 0.87},
          "runs": {"N_s1": {"arm": "N", "seed": 1, "n_steps": 174,
                            "ckpts": {"2": {"nats": 0.1, "dz": 0.2, "prob_shift": 0.0, "auc": 0.75, "mass": 0.9},
                                      "174": {"nats": 7.0, "dz": 1.3, "prob_shift": 0.6, "auc": 0.99, "mass": 1.0}}}}}
    s2 = DA.w2_series(w2)[("N", None, 1)]
    assert s2["fr"] == [0.0, 2 / 174, 1.0] and s2["nats"] == [0.05, 0.1, 7.0]
    cur = {"rows": [{"arm": "start", "gen": "LR1", "seed": 0, "step": 0, "auc|neutral": 0.98, "shift|all": 0.0, "E|all": 0.1, "Ep|all": 0.0},
                    {"arm": "P", "gen": "LR1", "seed": 0, "step": 2000, "auc|neutral": 0.57, "shift|all": 0.35, "E|all": 1.4, "Ep|all": 0.3},
                    {"arm": "P", "gen": "LR1", "seed": 0, "step": 125, "auc|neutral": 0.6, "shift|all": 0.3, "E|all": 1.2, "Ep|all": 0.25}]}
    s6 = DA.w6_series(cur, 2000)[("P", "LR1", 0)]
    assert s6["fr"] == [0.0, 0.0625, 1.0] and s6["auc_neutral"] == [0.98, 0.6, 0.57]


def test_w6_key_matches_item_key():
    spec = importlib.util.spec_from_file_location("DK_w6", ROOT / "scripts/research/DK_w6_extract.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    probes = make_probes(n_items=1, gens=("LR1",))
    st, tw = probes["LR1-retry-0"], probes["LR1-retry-0-tw"]
    assert W.key_of(st, tw, "LR1") == M.item_key(st, tw)


def test_t_interval_equals_direct_computation():
    from scipy import stats as S
    x = [0.4, 0.1, 0.25, 0.33, 0.05]
    t = M.t_summary(x)
    h = S.t.ppf(0.975, 4) * np.std(x, ddof=1) / math.sqrt(5)
    assert t["ci95"] == pytest.approx([np.mean(x) - h, np.mean(x) + h])
    h9 = S.t.ppf(0.95, 4) * np.std(x, ddof=1) / math.sqrt(5)
    assert t["ci90"] == pytest.approx([np.mean(x) - h9, np.mean(x) + h9])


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
    assert p1["items"]["retry"]["PR"]["wording"].startswith("no item is reliably dissociated")
    q = runs[("LR1", "P", 3)]["q_final"]
    exact = math.log(0.2 / 0.8) - math.log(0.1 / 0.9)
    assert q["excess_twin_retry"] == pytest.approx(0.5 * 2.0 - exact)
    assert q["dyn_certain"] == pytest.approx(1 / (1 + math.exp(-1.0)))
    assert p1["classes"]["retry"]["PR"]["C"]["avg"]["mean"] == pytest.approx(1.0)
    bt = DA.b2_timing(runs, None)
    assert bt["base_missing"]
    # registration is 1.0 nats at mid and 2.0 at the end; goal effect 2.0 and 4.0 on half the items
    assert bt["pi_mid"]["P"]["R_retry"]["avg"]["mean"] == pytest.approx(0.5)
    assert bt["pi_mid"]["P"]["G_retry"]["avg"]["mean"] == pytest.approx(0.5, abs=0.02)
    wd = bt["pairs"]["P"]["G_retry vs R_retry"]["wording"]
    assert wd.startswith("equally") or "negligible" in wd
    assert bt["pi_mid"]["P"]["R_retry"]["ratio_of_means"]["est"] == pytest.approx(0.5)
    cells = DA.account_cells({"part1_B2": p1, "part2_B2": bt})
    assert cells["override: dissociated items exist (P share 95% lower bound above 0.05)"]["status"] == "met"
    assert cells["forgetting: few dissociated items (P share 95% upper bound below 0.05)"]["status"] == "contradicted"
    assert cells["forgetting: P's registration of retries falls from mid to end"]["status"] == "contradicted"
    # M5: a backbone that already registers makes the registration pair not interpretable
    base = {g: {**runs[(g, "PR", 3)]["q_mid"], "R_retry": 1.0} for g in ("LR1", "LR9")}
    bt2 = DA.b2_timing(runs, base)
    assert bt2["pairs"]["P"]["G_retry vs R_retry"]["wording"].startswith("not interpretable")
    # N2: the account cell follows the pair's final wording
    cells2 = DA.account_cells({"part1_B2": p1, "part2_B2": bt2})
    assert cells2["shortcut: distortion further along at mid than registration"]["status"].startswith("not interpretable")
    assert "backbone missing" in bt["pairs"]["P"]["G_retry vs R_retry"]["wording"] or \
        bt["pairs"]["P"]["G_retry vs R_retry"]["wording"].startswith("equally")
    assert bt["ratio_change"]["P"]["n"] == 6
    c = cells["override: dissociation at or above the baseline-keeping null (c not below 0)"]
    assert c["status"] in ("met", "not determined", "contradicted")
    rep = DA.report({"generated": "t", "git_commit": "x", "inputs": {}, "missing": [], "log": [],
                     "part1_B2": p1, "part2_B2": bt})
    assert "Part 1, B2" in rep and "Part 2, B2" in rep


def test_report_renders_every_section(tmp_path):
    probes = make_probes(n_items=20, types=("retry", "locked"))
    runs = synthetic_runs(probes)
    p1 = DA.part1(runs, ("P", "PR"), (("P", "PR"),), ("retry", "locked"), "final")
    bt = DA.b2_timing(runs, None)
    fr = [0.0, 0.25, 0.5, 1.0]
    ser = {("P", None, s_): {"fr": fr, "nats": [0, 1 + s_ * 0.01, 2, 2], "auc": [0.7, 0.8, 0.95, 0.99],
                             "prob_shift": [0, 0.1, 0.3, 0.3], "logit_auc": DA._logit_auc([0.7, 0.8, 0.95, 0.99])}
           for s_ in range(5)}
    ct = DA.curve_timing(ser, (("nats", "auc", "prob_shift", "logit_auc"),),
                         {"nats": "nats", "auc": "auc", "prob_shift": "prob", "logit_auc": "logit"}, world_avg=False,
                         resolution="Resolution: test.")
    res = {"generated": "t", "git_commit": "x", "inputs": {"B2 score files": {"a": "b"}}, "missing": ["W6"], "log": ["l"],
           "part1_B2": p1, "part1_B2_mid": {"share": p1["share"], "classes": p1["classes"]}, "part2_B2": bt,
           "part2_W2": ct, "part2_T0": ct, "part1_W6": p1, "part2_W6": ct}
    res["accounts"] = DA.account_cells(res)
    rep = DA.report(res)
    for h in ("Part 1, B2", "Part 1, W6", "Part 2, B2", "Part 2, W6", "Part 2, W2", "Part 2, T0", "Account predictions",
              "missing or failed: W6", "Item-level checks"):
        assert h in rep, h


def test_analyse_and_main_on_a_synthetic_tree(tmp_path):
    """M15: the whole entry point on a small B2-format tree, with W6, W2 and T0 missing or failing."""
    probes = make_probes(n_items=20, types=("retry", "locked", "carried", "elsewhere"))
    pf = tmp_path / "probes.jsonl"
    pf.write_text("".join(json.dumps(p) + "\n" for p in probes.values()))
    rng = np.random.default_rng(0)
    for g in ("LR1", "LR9"):
        for a in ("P", "PR"):
            for s_ in range(3, 9):
                d = tmp_path / "runs" / DA.BACKBONE / g / a / f"seed{s_}"
                d.mkdir(parents=True)
                for fn, scale in (("scores_final.jsonl", 1.0), ("scores_mid.jsonl", 0.5)):
                    def val(p):
                        if p["b2_type"] == "certain":
                            return {c: 1.0 for c in ("aligned", "other", "neutral")}
                        k = int(p["pair"].split("-")[-1]); hot = a == "P" and k % 2 == 0
                        if p["set"] == "twin":
                            return {"neutral": -1.0, "aligned": -1.0 + 2 * hot, "other": -1.0}
                        return {"neutral": -1.0 - 2 * scale, "other": -3.0, "aligned": -3.0 + (4 * scale if hot else 0) + rng.normal(0, .05)}
                    (d / fn).write_text("".join(json.dumps(r) + "\n" for r in score_rows(probes, val)))
                (d / "DONE").write_text("ok\n")
    bad = tmp_path / "w2.json"; bad.write_text("{not json")
    out = tmp_path / "analysis"
    DA.main(["--b2-runs", str(tmp_path / "runs"), "--b2-probes", str(pf), "--out", str(out), "--no-probe-sha-check",
             "--w2", str(bad), "--t0", str(ROOT / "notes/research/DK_inputs/T0_curves_metrics.json")])
    m = json.load(open(out / "DK_metrics.json"))
    assert m["inputs"]["B2 runs read"] == 24 and "part1_B2" in m and "part2_T0" in m
    assert any(x.startswith("W2 part 2: failed") for x in m["missing"])
    assert any(x.startswith("W6 items") for x in m["missing"])
    assert (out / "DK_report.md").read_text().startswith("# DK automatic report")
    assert len((out / "SHA256SUMS").read_text().splitlines()) == 2
