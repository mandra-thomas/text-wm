"""Planted-data tests for XA (notes/research/XA_plan.md section 5). CPU, seconds.

    python scripts/research/XA_test.py

Builds a synthetic B2-format probe file and score files in a temporary folder, with known counteraction or
suppression, and checks that every XA quantity recovers what was planted.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import XA_lib as X  # noqa: E402
import XA_analysis as XA  # noqa: E402

RNG = np.random.default_rng(7)


def ref(qa, qo, qn, own=None):
    own = own or (qa, qo, qn)
    out = {}
    for c, q, w in zip(X.LINES, (qa, qo, qn), own):
        out[c] = {"ref": {"int": q, "obs_P": w, "obs_S": q, "obs_R": q, "obs_tester": q}, "task": X.LINES.index(c)}
    return out


def build(tmp: Path, n_items=60, gen="LR1"):
    """Probe file: n_items retry pairs (settled + twin), 40 open int probes, 20 settled int probes."""
    recs = []
    hl = RNG.integers(1, 6, n_items)
    for i in range(n_items):
        recs.append({"probe_id": f"s{i}", "gen": gen, "set": "bal", "b2_type": "retry", "determined": True,
                     "hist_len": int(hl[i]), "pair": f"p{i}", "cues": ref(0.0, 0.0, 0.0)})
        tw = ref(0.136, 0.071, 0.071) if gen == "LR9" else ref(0.1, 0.1, 0.1)    # LR9: legitimate twin effect
        recs.append({"probe_id": f"t{i}", "gen": gen, "set": "twin", "b2_type": "retry", "determined": False,
                     "hist_len": int(hl[i]), "pair": f"p{i}", "cues": tw})
    for i in range(40):
        recs.append({"probe_id": f"u{i}", "gen": gen, "set": "int", "b2_type": None, "determined": False,
                     "hist_len": 2, "stratum": "mid", "cues": ref(0.1, 0.1, 0.1, own=(0.6, 0.1, 0.1))})
    for i in range(20):
        recs.append({"probe_id": f"z{i}", "gen": gen, "set": "int", "b2_type": "retry", "determined": True,
                     "hist_len": 2, "stratum": "settled", "cues": ref(0.0, 0.0, 0.0)})
    p = tmp / "probes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return p, n_items


def write_scores(path: Path, rows: dict, tag="none"):
    with open(path, "w") as fh:
        for pid, (la, lo, ln) in rows.items():
            for c, L in zip(X.LINES, (la, lo, ln)):
                fh.write(json.dumps({"probe_id": pid, "role": c, "tag_mode": tag, "query_tag": "explore",
                                     "L_full": float(L), "mass_full": 0.999}) + "\n")


def planted_rows(n, mode: str, keep=0.5):
    """Twin: baseline b' (other line) and goal effect g'. Settled: every line lowered by r (counteraction), or the goal
    effect also scaled by keep (suppression), or scaled by exp(-0.3 r) (evidence-scaled suppression)."""
    bt = RNG.normal(-2.0, 0.7, n); gt = RNG.normal(2.5, 0.6, n); r = RNG.normal(3.0, 1.0, n)
    nt = bt + RNG.normal(0, 0.2, n)                      # twin neutral near the other line
    rows = {}
    g = gt.copy()
    if mode == "suppress":
        g = keep * gt
    elif mode == "reverse":
        g = -gt
    elif mode == "scaled":
        g = gt * np.exp(-0.3 * r)
    for i in range(n):
        rows[f"t{i}"] = (bt[i] + gt[i], bt[i], nt[i])
        rows[f"s{i}"] = (bt[i] - r[i] + g[i], bt[i] - r[i], nt[i] - r[i])
    for i in range(40):
        rows[f"u{i}"] = (-1.0, -2.2, -2.2)
    for i in range(20):
        rows[f"z{i}"] = (-1.0, -3.0, -3.0)
    return rows, dict(bt=bt, gt=gt, r=r, g=g)


def close(a, b, tol=1e-9, msg=""):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def test_elementary():
    q = np.array([0.0, 0.1, 0.5, 0.9, 1.0]); L = np.array([-3.0, -1.0, 0.2, 2.0, 4.0])
    p = X.sig(L)
    kl_direct = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0) + \
        np.where(q < 1, (1 - q) * np.log(np.where(q < 1, 1 - q, 1) / (1 - p)), 0)
    assert np.allclose(X.ce_bern(q, L) - X.entropy_bern(q), kl_direct), "CE - H must equal KL"
    assert np.allclose(X.kl_bern_clip(q, p), kl_direct), "clipped KL equals KL away from the clip"
    b0, g0, b1, g1 = RNG.normal(-1, 1, 50), RNG.normal(2, 1, 50), RNG.normal(-4, 1, 50), RNG.normal(2, 1, 50)
    for f in (X.f_dp, X.f_flip):
        sh = X.shapley2(f, b0, g0, b1, g1)
        close(sh["baseline_part"] + sh["goal_part"], sh["total"], 1e-12, "Shapley parts sum to the total")
    sh = X.shapley2(X.f_dp, b0, g0, b0, g0 * 0.3)
    close(sh["baseline_part"], 0.0, 1e-12, "no baseline change, no baseline part")
    # variance components recover planted shares
    I, S = 300, 40
    Y = RNG.normal(0, 1.0, (I, 1)) + RNG.normal(0, 0.5, (1, S)) + RNG.normal(0, 0.7, (I, S))
    vc = X.variance_components(Y)
    assert abs(vc["var_item"] - 1.0) < 0.2 and abs(vc["var_seed"] - 0.25) < 0.15 and abs(vc["var_resid"] - 0.49) < 0.05, vc


def run_one(tmp, probes, mode, keep=0.5, seed=0):
    rows, truth = planted_rows(60, mode, keep)
    d = tmp / f"runs/base/LR1/P/seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    write_scores(d / "scores_final.jsonl", rows)
    (d / "DONE").write_text("ok")
    idx = X.ProbeIndex(probes)
    L, M, nmiss = X.load_scores(d / "scores_final.jsonl", idx)
    assert nmiss == 0
    return X.run_metrics(L, idx, "LR1", "obs_P"), truth, idx, L


def test_counteraction(tmp, probes):
    m, t, idx, L = run_one(tmp, probes, "counter")
    close(m["G_retry"], m["Gt_retry"], 1e-9, "counteraction: settled goal effect equals twin goal effect")
    close(m["gap_retry"], 0.0, 1e-9, "counteraction: gap 0")
    close(m["dec_dp_goal_part_retry"], 0.0, 1e-12, "counteraction: no goal part in the probability decomposition")
    close(m["dec_flip_goal_part_retry"], 0.0, 1e-12, "counteraction: no goal part in the flip decomposition")
    close(m["dec_dp_baseline_part_retry"], m["dec_dp_total_retry"], 1e-12, "counteraction: all baseline")
    assert m["Gp_retry"] < m["Gpt_retry"], "saturation compresses the probability shift"
    close(m["slope_gap_on_R_retry"], 0.0, 1e-9, "counteraction: zero slope")
    close(m["R_retry"], float(np.mean(t["r"])), 1e-9, "registration recovers the planted shift")
    close(m["Ra_retry"], m["Ro_retry"], 1e-9, "identity: equal per-line registration")


def test_suppression(tmp, probes):
    m, t, idx, L = run_one(tmp, probes, "suppress", keep=0.4)
    close(m["G_retry"] / m["Gt_retry"], 0.4, 1e-9, "planted retention 0.4")
    close(m["gap_retry"], m["Ra_retry"] - m["Ro_retry"], 1e-9, "identity g' - g = r_a - r_o")
    assert m["dec_dp_goal_part_retry"] < 0 and m["dec_dp_baseline_part_retry"] < 0
    sh = X.shapley2(X.f_dp, t["bt"], t["gt"], t["bt"] - t["r"], t["g"])
    close(m["dec_dp_goal_part_retry"], sh["goal_part"], 1e-9, "goal part as planted")
    m2, *_ = run_one(tmp, probes, "scaled", seed=1)
    assert m2["slope_gap_on_R_retry"] > 0.2, f"evidence-scaled suppression gives a positive slope: {m2['slope_gap_on_R_retry']}"
    assert m2["slope_gap_on_R_fe_retry"] > 0.2


def test_flag(tmp, probes):
    m, t, idx, L = run_one(tmp, probes, "counter")
    close(m["share_from_open"] + m["share_from_settled"], 1.0, 1e-9, "flag shares sum to 1")
    n_u, n_s = 40 * 3, 20 * 3
    close(m["flag"], (m["flag_open"] * n_u + m["flag_settled"] * n_s) / (n_u + n_s), 1e-9, "flag is the weighted mean")
    # open probes: own aligned 0.6 against model sigmoid(-1) = 0.27: the model undershoots its own reference
    assert m["dev_own_aligned_und"] < 0
    close(m["dev_own_aligned_und"], -1.0 - math.log(0.6 / 0.4), 1e-9, "signed deviation from own reference")
    # settled goal removed: aligned replaced by neutral on settled int probes lowers the settled KL
    assert m["flag_settled_goal_removed"] < m["flag"]
    close(m["A_und"], -1.0 + 2.2, 1e-9, "aligned against neutral"); close(m["O_und"], 0.0, 1e-9, "other against neutral")


def test_reversal_tags_nan(tmp, probes):
    m, t, idx, L = run_one(tmp, probes, "reverse", seed=2)
    close(m["share_reversed_retry"], 1.0, 1e-12, "planted reversal: every item reversed")
    close(m["share_amplified_retry"], 0.0, 1e-12, "planted reversal: none amplified")
    rows, _ = planted_rows(60, "counter")
    d = tmp / "tagged"; d.mkdir(exist_ok=True)
    write_scores(d / "s.jsonl", rows, tag="tag")
    Lt, _, miss_t = X.load_scores(d / "s.jsonl", idx, "tag")
    Ln, _, miss_n = X.load_scores(d / "s.jsonl", idx, "none")
    assert miss_t == 0 and miss_n == idx.n * 3, (miss_t, miss_n)
    # missing predictions give no loss and no flag contribution (NaN-safe), never a silent zero
    Lm = Lt.copy(); Lm[:, :] = np.nan
    lm = X.losses(Lm, idx, "LR1", "obs_P")
    assert not any(k.endswith("|ece") and v == 0.0 for k, v in lm.items()), "ECE of missing predictions"
    assert X.flag_metrics(Lm, idx, "LR1", "obs_P") == {}
    r = X.ratio_of_means([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    close(r["ratio"], 0.5, 1e-12, "ratio of means")


def test_pipeline(tmp):
    """Full driver on a planted B2-format tree: two backbones, both worlds, P and PR, three seeds (with midpoint
    files for the first). LR9 twins carry a legitimate goal effect of logit(0.136) - logit(0.071)."""
    root = {}
    XA.ALLOW_PROBES = ""                      # synthetic probe file: no B2 hash
    for lab, base, mode in (("a", "OLMo-2-0425-1B", "counter"), ("b", "OLMo-2-1124-7B", "suppress")):
        rt = tmp / lab
        (rt / "probes").mkdir(parents=True, exist_ok=True)
        recs = []
        for gen in ("LR1", "LR9"):
            sub = tmp / f"pf_{lab}_{gen}"
            sub.mkdir(parents=True, exist_ok=True)
            p, _ = build(sub, gen=gen)
            for line in open(p).read().splitlines():
                r = json.loads(line)
                r["probe_id"] = f"{gen}-{r['probe_id']}"
                recs.append(json.dumps(r))
        (rt / "probes" / "probes.jsonl").write_text("\n".join(recs) + "\n")
        for gen in ("LR1", "LR9"):
            for arm in ("P", "PR"):
                for s in (3, 4, 5):
                    rows, _ = planted_rows(60, mode if arm == "P" else "counter", 0.5)
                    d = rt / "runs" / base / gen / arm / f"seed{s}"
                    d.mkdir(parents=True, exist_ok=True)
                    write_scores(d / "scores_final.jsonl", {f"{gen}-{k}": v for k, v in rows.items()})
                    write_scores(d / "scores_mid.jsonl", {f"{gen}-{k}": v for k, v in rows.items()
                                                          if k[0] in "st"})
                    (d / "DONE").write_text("ok")
        root[lab] = rt
    out = tmp / "out"
    XA.main(["--out", str(out), "--b2", str(root["a"]), "--b7", str(root["b"])])
    res = json.load(open(out / "XA_metrics.json"))
    for gen in ("LR1", "LR9"):
        r1 = res["ratios"][f"OLMo-1B|P|{gen}"]["ret_raw_retry"]["ratio"]
        r7 = res["ratios"][f"OLMo-7B|P|{gen}"]["ret_raw_retry"]["ratio"]
        close(r1, 1.0, 1e-9, f"pipeline {gen}: counteraction raw retention 1")
        close(r7, 0.5, 1e-9, f"pipeline {gen}: planted raw retention 0.5")
    # LR9 benchmark under counteraction: the excess ratio is g'/(g' - D') > 1, not 1 (review 1)
    D = math.log(0.136 / 0.864) - math.log(0.071 / 0.929)
    v = res["arms"]["OLMo-1B|P|LR9"]
    close(v["Dt_int_retry"]["mean"], D, 1e-9, "LR9 legitimate twin effect")
    ex = res["ratios"]["OLMo-1B|P|LR9"]["ret_excess_retry"]["ratio"]
    close(ex, v["G_retry"]["mean"] / (v["Gt_retry"]["mean"] - D), 1e-9, "LR9 excess ratio benchmark")
    assert ex > 1
    close(res["ratios"]["OLMo-1B|P|LR1"]["ret_excess_retry"]["ratio"], 1.0, 1e-9, "LR1 excess ratio 1")
    cm = res["cross_model"]["OLMo-7B-OLMo-1B|P|LR1"]
    assert cm["seeds"] == [3, 4, 5]
    dec = res["cross_model_decomp"]["OLMo-7B-OLMo-1B"]["LR1|retry"]["settled"]
    close(dec["dp_baseline_part"]["mean"] + dec["dp_goal_part"]["mean"], dec["dp_total"]["mean"], 1e-9, "decomp sums")
    # midpoint label: same scores as the final ones here, so every final-minus-mid difference is 0
    mm = res["cross_model"]["OLMo-1B-OLMo-1B-mid|P|LR1"]
    close(mm["G_retry"]["a_minus_b"]["mean"], 0.0, 1e-12, "mid against final")
    assert res["meta"]["crosscheck"]["_status"]["pass"]
    assert (out / "XA_report.md").read_text().startswith("# XA automatic report")
    print("pipeline ok:", r1, r7)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        probes, _ = build(tmp)
        test_elementary(); print("elementary ok")
        test_counteraction(tmp, probes); print("counteraction ok")
        test_suppression(tmp, probes); print("suppression ok")
        test_flag(tmp, probes); print("flag ok")
        test_reversal_tags_nan(tmp, probes); print("reversal, tags, NaN ok")
        test_pipeline(tmp)
    print("ALL TESTS PASSED")
