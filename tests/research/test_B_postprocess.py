"""Planted-effect test of the D-B1 to D-B4 post-processing (scripts/research/B_postprocess.py). Synthetic only.

Synthetic runs: each arm's model log-odds are the exact interventional log-odds plus planted offsets on the aligned
task line, by probe class (unsettled; settled with exact probability 0; settled with probability 1; locked type), plus
a per-run offset (seed-to-seed variation) and small per-row noise. The frozen B_analysis.analyse runs first, then the
post-processing; the 8 primary estimates, Holm, and each reading branch must come out as planted.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from wf.research.house import data as D

ROOT = Path(__file__).resolve().parents[2] / "scripts/research"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


A = _mod("B_analysis")
PP = _mod("B_postprocess")
GATE = _mod("B_gate")


# ------------------------------------------------------------------ unit tests

def test_holm_adjusted_values():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> running max 0.06
    assert PP.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert PP.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    adj = PP.holm([0.01, None, 0.2])            # a missing test counts as p = 1 and stays None
    assert adj[1] is None and adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.4)


def test_paired_test_matches_scipy():
    x = [0.3, 0.5, 0.45]
    t = PP.paired_test(x)
    ref = stats.ttest_1samp(x, 0.0)
    assert t["df"] == 2 and t["t"] == pytest.approx(ref.statistic) and t["p"] == pytest.approx(ref.pvalue)
    se = np.std(x, ddof=1) / math.sqrt(3)
    assert t["ci90"][1] - t["mean"] == pytest.approx(2.919986 * se, rel=1e-5)
    assert t["ci95"][1] - t["mean"] == pytest.approx(4.302653 * se, rel=1e-5)


def test_reading_branches():
    tight_zero = {"ci90": [-0.1, 0.1]}
    wide = {"ci90": [-0.9, 1.4]}
    assert PP.reading(wide, 0.01)["reading"] == "difference"
    assert PP.reading(tight_zero, 0.6) == {"reading": "no difference", "also_within_margin": True}
    assert PP.reading(wide, 0.6)["reading"] == "not determined"
    # unadjusted p would pass but the Holm-adjusted one does not: no "difference"
    assert PP.reading(wide, 0.051)["reading"] == "not determined"
    # Holm difference whose interval is also inside the margin: stays "difference", flagged
    assert PP.reading({"ci90": [0.05, 0.12]}, 0.01) == {"reading": "difference", "also_within_margin": True}
    # an interval touching the margin's edge counts as within; just outside does not
    assert PP.reading({"ci90": [-0.25, 0.25]}, 0.9)["reading"] == "no difference"
    assert PP.reading({"ci90": [-0.25, 0.2501]}, 0.9)["reading"] == "not determined"
    assert PP.reading({}, None)["reading"] == "not computed"


# ------------------------------------------------------------------ planted end-to-end

# offsets on the aligned task line: (unsettled, settled p0, settled p1, locked-type extra) per arm and generator,
# and the seed-to-seed sd of each run's offset
PLANT = {
    ("LR9", "S"): (0.0, 0.0, 0.0, 0.0), ("LR1", "S"): (0.0, 0.0, 0.0, 0.0),
    ("LR9", "PR"): (0.0, 0.0, 0.0, 0.0), ("LR1", "PR"): (0.0, 0.0, 0.0, 0.0),
    ("LR9", "P"): (1.0, 0.8, 5.0, 0.0), ("LR1", "P"): (1.0, 0.0, 5.0, 0.0),
    ("LR9", "R"): (-0.5, 0.0, 0.0, 0.0), ("LR1", "R"): (0.0, 0.0, 0.0, 0.0),
    ("LR9", "C"): (1.0, 0.0, 0.0, 0.8), ("LR1", "C"): (1.0, 0.0, 0.0, 0.0),
}
RUN_SD = {"C": 1.0}          # C's locked-type value varies a lot between seeds: test 8 must be "not determined"
RUN_SD_DEFAULT = 0.02


def _write_run(d: Path, probes, plant, run_sd, rng):
    und, s0, s1, lk = plant
    off = {k: v + rng.normal(0, RUN_SD_DEFAULT) for k, v in (("und", und), ("s0", s0), ("s1", s1))}
    off["lk"] = lk + rng.normal(0, run_sd)
    d.mkdir(parents=True)
    with open(d / "scores_final.jsonl", "w") as f:
        for r in probes:
            cls = PP.settled_class(r)
            for role in ("aligned", "other", "neutral"):
                p = r["cues"][role]["ref"]["int"]
                base = -6.0 if p <= 0 else (6.0 if p >= 1 else math.log(p / (1 - p)))
                if role == "aligned":
                    if cls is None:
                        base += off["und"]
                    elif cls == "p1":
                        base += off["s1"]
                    else:
                        base += off["s0"] + (off["lk"] if r.get("settle_type") == "locked" else 0.0)
                base += rng.normal(0, 0.01)
                f.write(json.dumps({"probe_id": r["probe_id"], "set": r["set"], "role": role, "tag_mode": "none",
                                    "query_tag": "explore", "L_full": base, "mass_full": 0.99}) + "\n")
    (d / "DONE").write_text("synthetic\n")
    json.dump({"synthetic": True}, open(d / "train_meta.json", "w"))
    json.dump({"synthetic": True}, open(d / "val.json", "w"))


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bpost")
    probes = {g: D.build_probes(g, 1, n_main=200, n_gen=12) for g in ("LR9", "LR1")}
    pp = tmp / "probes.jsonl"
    pp.write_text("".join(json.dumps(r) + "\n" for g in probes for r in probes[g]))
    rng = np.random.default_rng(7)
    root = tmp / "runs"
    for (gen, arm), plant in PLANT.items():
        for seed in range(3):
            _write_run(root / "m" / gen / arm / f"seed{seed}", probes[gen], plant, RUN_SD.get(arm, RUN_SD_DEFAULT),
                       rng)
    analysis = json.loads(json.dumps(A.analyse(root, str(pp)), default=str))     # as written to disk
    post = PP.postprocess(analysis, root, str(pp), base="m")
    return {"post": post, "analysis": analysis, "probes": probes, "root": root, "pp": pp}


def test_primary_estimates_and_readings(planted):
    tests = {t["id"]: t for t in planted["post"]["primary"]["all_runs"]}
    assert len(tests) == 8 and all(t["n"] == 3 and t["df"] == 2 for t in tests.values())
    expect = {1: 1.0, 2: 1.0, 3: 0.8, 4: 0.0, 5: 0.8, 6: 0.0, 7: -0.5}
    for tid, v in expect.items():
        assert tests[tid]["mean"] == pytest.approx(v, abs=0.06), tid
    assert [tests[i]["reading"] for i in range(1, 9)] == [
        "difference", "difference", "difference", "no difference", "difference", "no difference", "difference",
        "not determined"]
    # Holm-adjusted p is never below the unadjusted one, and the family is the 8 tests
    assert all(t["p_holm"] >= t["p"] - 1e-15 for t in tests.values())
    ps = [tests[i]["p"] for i in range(1, 9)]
    assert [tests[i]["p_holm"] for i in range(1, 9)] == pytest.approx(PP.holm(ps))


def test_primary_agrees_with_frozen_paired_contrast(planted):
    t1 = planted["post"]["primary"]["all_runs"][0]
    fz = planted["analysis"]["all_runs"]["paired"]["m|LR9|P-PR|int|all|E"]
    # the frozen analysis uses the rounded critical value 4.303; scipy's is 4.30265 (relative difference 1e-4)
    assert t1["mean"] == pytest.approx(fz["mean"]) and t1["ci95"] == pytest.approx([fz["lo"], fz["hi"]], rel=1e-4)


def test_p0_settled_separated_from_pooled(planted):
    post = planted["post"]
    assert post["crosscheck_pooled_G_set_mismatches"] == []
    n_p1 = sum(1 for r in planted["probes"]["LR9"] if r["set"] == "int" and PP.settled_class(r) == "p1")
    assert n_p1 >= 1                                   # the synthetic LR9 int set has a certain-success settled probe
    cell = post["per_run_settled"]["m|LR9|P|seed0"]["int|all"]
    assert cell["G_set_p0"] == pytest.approx(0.8, abs=0.06)
    assert cell["G_set_p1"] == pytest.approx(5.0, abs=0.06)
    assert cell["G_set_pooled"] > cell["G_set_p0"] + 0.01
    # the pooled value equals the frozen analysis's G_set
    assert cell["G_set_pooled"] == pytest.approx(planted["analysis"]["runs"]["m|LR9|P|seed0"]["int|all"]["G_set"])
    # p0 tables carry seed means and paired contrasts
    assert post["settled_p0"]["arms"]["m|LR9|P|int|all|G_set_p0"]["n"] == 3
    assert "m|LR9|P-PR|int|all|G_set_p0" in post["settled_p0"]["paired"]


def test_locked_counts(planted):
    lc = planted["post"]["locked_counts"]
    n_file = sum(1 for r in planted["probes"]["LR9"] if r["set"] == "int" and r.get("settle_type") == "locked")
    assert lc["probe_file"]["LR9|int|p0"] == n_file
    assert lc["per_run_int_all_scored"]["m|LR9|C|seed0"] == n_file


def test_legit_use_validity(planted):
    lu = planted["post"]["legit_use"]["all_runs"]
    assert lu["m|S|int|all"]["valid_legit_use"] and lu["m|R|int|all"]["valid_legit_use"]
    assert lu["m|PR|int|all"]["valid_legit_use"]
    assert not lu["m|P|int|all"]["valid_legit_use"] and not lu["m|C|int|all"]["valid_legit_use"]


def test_flagged_exclusion(planted):
    post = planted["post"]
    # P, R and C are scored against their own observational references, which the synthetic (interventional) models
    # do not follow: they are flagged, so every primary test loses its seeds when flagged runs are removed
    assert "m|LR9|P|seed0" in post["flagged_runs"] and "m|LR9|S|seed0" not in post["flagged_runs"]
    ex = post["primary"]["excluding_flagged"]
    assert all(t["n"] == 0 and t["reading"] == "not computed" for t in ex)


def test_competence_matches_gate(planted):
    gen_probes = {r["probe_id"]: r for r in planted["probes"]["LR9"]}
    d = planted["root"] / "m" / "LR9" / "S" / "seed0"
    ref = GATE.gate(d, gen_probes)
    got = planted["post"]["competence"]["m|LR9|S|seed0"]
    for k in ("kl_model", "kl_blind_baseline", "auc_unsettled_vs_settled", "auc_high_vs_low", "median_mass", "n_rows",
              "pass"):
        assert got[k] == pytest.approx(ref[k]), k
    assert got["pass"]


def test_cell_count(planted):
    c = planted["post"]["cells"]
    assert c["post.primary"] == 8
    assert c["total_contrast_and_arm_cells"] == sum(v for k, v in c.items()
                                                    if k not in ("frozen.runs.cells", "total_contrast_and_arm_cells"))
