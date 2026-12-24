"""FACT frozen analysis on planted data: readings, thresholds at equality, power, seal, loader, outputs, regression.

Optional, for a full check: FACT_REFERENCE_CODE (the reference script; syntax-tree equality of the port) and FACT_FULL
(the .full.json that `python -m wf.research.fact.simhelpers` writes; the 20-seed planted worlds)."""
import ast
import copy
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from wf.research.fact import analysis as AN
from wf.research.fact import house as H
from wf.research.fact import items as I
from wf.research.fact import load as LD
from wf.research.fact import params as PR
from wf.research.fact import simhelpers as SH

FIX = json.loads((Path(__file__).parent / "fixtures" / "fact_analysis_reference.json").read_text())
SRC = Path(AN.__file__)


def js(x):
    return json.loads(json.dumps(x, default=float))


@pytest.fixture(autouse=True)
def _constants():
    with SH.simulation_constants():
        yield


@pytest.fixture(scope="module")
def world():
    """One planted reference world: arms, gate data, dev report."""
    with SH.simulation_constants():
        r = np.random.default_rng([20261222, 9])
        P = dict(SH.REF, cell_sd=1.0)
        dev = js(SH.dev_stage(P, r, n_conf=96, check_seal=True))
        A, prac = SH.simulate(P, 96, r)
    return A, prac, dev


# ---------- constants and port

def test_thresholds_are_computed():
    assert abs(AN.NI_TOL - 0.020298420219054) < 1e-12 and abs(AN.GSTAR - 0.10149210109527) < 1e-12
    assert AN.NI_TOL == AN.NI_FRAC * AN.GSTAR
    names = [n for n in ast.walk(ast.parse(SRC.read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    assert not [n.value for n in names if 0.0202 < n.value < 0.0204]


def test_frozen_constants():
    with SH.simulation_constants(10000, 2000, 10000):
        frozen = AN.REPS, AN.POW_SIMS, AN.POW_REPS
    src = SRC.read_text()
    got = tuple(int(re.search(rf"^{k} = (\d+)", src, re.M).group(1)) for k in ("REPS", "POW_SIMS", "POW_REPS"))
    assert got == frozen == (10000, 2000, 10000)
    assert "environ.get" not in src


def _defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.skipif("FACT_REFERENCE_CODE" not in os.environ, reason="reference script not given")
def test_port_is_verbatim():
    ref = ast.parse(Path(os.environ["FACT_REFERENCE_CODE"]).read_text())
    a, b = _defs(ref), _defs(ast.parse(SRC.read_text()))
    c = _defs(ast.parse(Path(SH.__file__).read_text()))
    same = "arm_stats gates ctrl_test holm reading_R reading_RE reading_R30 target_point worst worst30 outcomes_text " \
           "reduction_grade outcome_anomaly headline_suffix assert_outcomes r_establish_power _pow_base sig9 ni_reading " \
           "ni_power layer1_status f4_items dev_report analyse shifts boot_p boot_ci rnd sig lgt xc tsum ols".split()
    for n in same:
        assert ast.dump(a[n]) == ast.dump(b[n]), n
    for n in "base_logit simulate summarise one_run _task run_many _brute_power".split():
        assert ast.dump(a[n]) == ast.dump(c[n]), n
    dump = lambda f, k: [ast.dump(s) for s in f.body[k:]]  # noqa: E731
    assert dump(a["dev_stage"], 2) == dump(b["dev_from_arms"], 1)            # docstring and the simulation call dropped
    assert dump(a["Boot"].body[1], 0) == dump(b["Boot"].body[1], 0)
    skip = {"POW_SIMS", "POW_REPS", "REPS", "N_CONF"}
    con = lambda t: {n.targets[0].id: ast.dump(n.value) for n in t.body  # noqa: E731
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id.isupper()}
    ra, rb = con(ref), con(ast.parse(SRC.read_text()))
    shared = (set(ra) & set(rb)) - skip
    assert {"NI_TOL", "GSTAR", "R_THR", "R_POWER", "NI_POWER", "KC", "FAMC", "M", "R_POWER_ARMS", "ROWS"} <= shared
    assert not [k for k in shared if ra[k] != rb[k]]


# ---------- regression at fixed seeds (records of the reference output)

@pytest.mark.parametrize("name", list(FIX["records"]))
def test_reproduces_reference_record(name):
    case, noise = name.split("|noise")
    k = list(SH.scen).index(case)
    got = SH.one_run(SH.scen[case], float(noise), [20261222, k, int(float(noise) * 100), 0], check_seal=True)["v4"]
    assert SH.differences(FIX["records"][name], js(got)) == []


def test_unit_checks_and_missing_field():
    assert SH.differences(FIX["unit"], js(SH.unit_checks())) == []
    got = js(SH.missing_dev_field())
    assert SH.differences(FIX["missing_dev_field_v8"], got) == []
    assert all(v.startswith("hard error") for v in got["cases"].values()) and "invariant" in got["seal_test"]


def test_f4_values_cap_and_monotonicity():
    assert AN.f4_items(0.0817, 29)["items"] == 192 and AN.f4_items(0.0584, 32)["items"] == 176
    big = AN.f4_items(0.3, 32)
    assert big["items"] == 320 and big["cap_binding"]
    n = [AN.f4_items(s, 30)["items"] for s in np.linspace(0.02, 0.2, 40)]
    assert n == sorted(n) and all(x % 16 == 0 for x in n)


def test_power_matches_brute_force_and_size():
    mom = {"var_arm": 0.36, "var_ORD": 0.36, "cov": 0.18, "m_ORD": 0.5}
    p = AN.r_establish_power(mom, 100)
    assert abs(p - 0.73) <= 0.05 and abs(p - SH._brute_power(100, 0.5, 0.6, 0.6, 0.5, sims=400, reps=1000)) <= 0.07
    assert AN.r_establish_power(mom, 100, r_plan=0.0) <= 0.045
    assert AN.r_establish_power(mom, 200) >= p
    assert AN.r_establish_power(None, 100) is None


# ---------- every threshold at exact equality

def test_thresholds_at_equality():
    t, up, dn = AN.NI_TOL, lambda x: math.nextafter(x, 9), lambda x: math.nextafter(x, -9)
    assert AN.ni_reading(0.0, t, 1.0) == "met (established)" and AN.ni_reading(0.0, up(t), 1.0) == AN.NI_NOTSHOWN
    assert AN.ni_reading(t, 1.0, 1.0) == AN.NI_NOTSHOWN and AN.ni_reading(up(t), 1.0, 1.0) == AN.NI_INF
    assert AN.ni_reading(0.0, 1.0, 0.80) == AN.NI_NOTSHOWN
    assert AN.ni_reading(0.0, 1.0, dn(0.80)) == "inconclusive (underpowered)"
    assert AN.reading_RE(0.2, 0.0, 0.5, 0.80) == AN.RE_NS and AN.reading_RE(0.2, 0.0, 0.5, dn(0.80)) == AN.RE_UP
    assert AN.reading_RE(0.2, up(0.0), 0.5, 1.0) == AN.RE_EST
    assert AN.reading_RE(-0.2, -0.5, 0.0, 1.0) == AN.RE_NS and AN.reading_RE(-0.2, -0.5, dn(0.0), 1.0) == AN.RE_NEG
    assert AN.reading_R30(0.4, 0.30, 0.5) == AN.R30_EST and AN.reading_R30(0.4, dn(0.30), 0.5) == AN.R30_ND
    assert AN.reading_R30(0.2, 0.1, 0.30) == AN.R30_ND and AN.reading_R30(0.2, 0.1, dn(0.30)) == AN.R30_EXC
    assert AN.target_point(0.30) == "met" and AN.target_point(dn(0.30)) == "not met"
    # a rounded margin would change this reading
    assert AN.ni_reading(0.0, 0.0203, 1.0) == AN.NI_NOTSHOWN and AN.ni_reading(0.0, 0.02029, 1.0) == "met (established)"


def _equal_errors(A, own_blind):
    """ORD made equal to its blind arm on every cell: its legitimate benefit is exactly 0 for every item."""
    A = copy.deepcopy(A)
    A["NEUTRAL"] = {k: A["ORD"][k] for k in ("P", "u1", "u0", "PB")}
    if own_blind:
        A["FACT-noG"] = {k: A["FACT"][k] for k in ("P", "u1", "u0", "PB")}
    return A


def test_zero_benefit_gives_qualifier_and_no_evidence_use(world):
    A, prac, dev = world
    r = AN.analyse(_equal_errors(A, True), prac, dev, np.random.default_rng(3))
    assert r["ORD_benefit_lo95"] == 0 and r["ORD_no_benefit"]
    assert r["layer1"]["FACT"]["status"].endswith(AN.QUAL) and AN.QUAL in r["summary"]
    assert r["layer1"]["FACT"]["G_ci95"][0] == 0 and r["layer1"]["FACT"]["evidence_use"] == "not shown"
    r = AN.analyse(A, prac, dev, np.random.default_rng(3))
    assert not r["ORD_no_benefit"] and AN.QUAL not in r["summary"] + r["tradeoff"]


# ---------- summary contract and display

@pytest.mark.parametrize("name", list(FIX["records"]))
def test_summary_contract(name):
    r = FIX["records"][name]
    head = r["summary"].startswith("selective by factorization")
    AN.assert_outcomes(r["summary"], 1 if head else 2)
    assert "(ii) evidence use" in r["summary"] and (head == r["selective"])
    AN.assert_outcomes(r["tradeoff"], r["tradeoff"].count("reduction outcomes: "))
    with pytest.raises(AssertionError):
        AN.assert_outcomes("FACT selective mitigation (established)", 1)
    with pytest.raises(AssertionError):
        AN.assert_outcomes(r["summary"].replace("grade: ", ""), 1 if head else 2)


def test_status_never_carries_the_below_target_suffix(world):
    A, prac, dev = world
    r = AN.analyse_frozen(A, prac, dev, 3)
    for a, x in r["layer1"].items():
        assert "below the 30% target" not in x["status"] and "at least 30% not determined" not in x["status"]
        assert x["printed"].startswith(a if a == "FACT" else f"{a} (comparison, unadjusted)")
        assert x["printed"].endswith(x["R_outcomes"])
    assert AN.headline_suffix(AN.GR_BELOW) == ", below the 30% target" and AN.headline_suffix(AN.GR_30) == ""


def test_display_rule():
    t = AN.NI_TOL
    lo_side, hi_side = AN.deciding_NI(-0.01, 0.02026, 1.0), AN.deciding_NI(-0.01, 0.02034, 1.0)
    for d, x in ((lo_side, 0.02026), (hi_side, 0.02034)):
        rec = AN.display_record(d)
        assert rec["threshold_display"][0] == f"D 95% upper bound {x!r} against {t!r} {AN.NOTE}" and not rec["near_threshold"]
    assert AN.ni_reading(-0.01, 0.02026, 1.0) == "met (established)" and AN.ni_reading(-0.01, 0.02034, 1.0) == AN.NI_NOTSHOWN
    assert AN.display_record(AN.deciding_NI(-0.01, 0.0201, 1.0))["threshold_display"] == []
    assert AN.display_record(AN.deciding_NI(-0.01, t - 5e-10, 1.0))["near_threshold"]
    assert not AN.display_record(AN.deciding_NI(-0.01, t - 2e-9, 1.0))["near_threshold"]
    # powers and the lower bound count only where the rule consults them
    assert len(AN.deciding_NI(-0.01, 0.01, 0.80)) == 1 and len(AN.deciding_NI(-0.01, 0.03, 0.80)) == 3
    assert [d["quantity"] for d in AN.deciding_R("UN", 0.5, 0.4, 0.6, 0.8)] == \
        ["R[UN] point estimate", "R[UN] 95% lower bound", "R[UN] 95% lower bound"]
    assert AN.display_record(AN.deciding_R("UN", 0.2, -0.1, 0.5, 0.80))["near_threshold"]


def test_wrapper_changes_no_reading(world):
    A, prac, dev = world
    base, r = js(AN.analyse(A, prac, dev, np.random.default_rng(5))), js(AN.analyse_frozen(A, prac, dev, 5))
    for k in base:
        if k != "layer1":
            assert r[k] == base[k], k
    for a, x in base["layer1"].items():
        assert {k: r["layer1"][a][k] for k in x} == x
        for F, v in x.get("R", {}).items():
            assert round(r["layer1"][a]["unrounded"]["families"][F]["lo95"], 4) == v["ci95"][0]


# ---------- pipeline facts

def test_identities_and_assertions(world):
    A, prac, dev = world
    S = np.arange(96)
    f, x = AN.arm_stats(A["FACT"], S, AN.FAMC, AN.KC)[1], AN.arm_stats(A["BELIEF-XD"], S, AN.FAMC, AN.KC)[1]
    assert max(np.abs(f[c] - x[c]).max() for c in AN.CELLS) < 1e-9
    bad = dict(A, **{"BELIEF-XD": dict(A["BELIEF-XD"], P={c: v * 0.9 for c, v in A["BELIEF-XD"]["P"].items()})})
    with pytest.raises(AssertionError, match="BELIEF-XD"):
        AN.analyse(bad, prac, dev, np.random.default_rng(1))


def test_seal_detects_a_leak(world, monkeypatch):
    A = SH.simulate(dict(SH.REF, cell_sd=1.0), 32, np.random.default_rng(1))[0]
    AN.dev_from_arms(A, 32, check_seal=True)
    real = AN.dev_report
    monkeypatch.setattr(AN, "dev_report", lambda so, sfam, *a, **k: dict(real(so, sfam, *a, **k), x=float(sfam["UN"].mean())))
    with pytest.raises(AssertionError, match="leaks"):
        AN.dev_from_arms(A, 32, check_seal=True)


def test_control_without_shift_is_never_positive():
    r = np.random.default_rng(0)
    o = 0.4 + r.normal(0, 0.1, 96)
    bt = AN.Boot(96, r)
    flat, y = r.normal(0.02, 0.05, 96), r.normal(-0.02, 0.05, 96)            # below the margin 0.05
    t = AN.ctrl_test(bt, flat, y, o, AN.M["UN"])
    assert not t["material"] and t["eff"] < 0 and not AN.holm({"x": (t["eff"], 0.0)})["x"]
    t = AN.ctrl_test(bt, o, y, o, AN.M["UN"])
    assert t["material"] and AN.holm({"x": (t["eff"], t["p"])})["x"]


@pytest.mark.parametrize("sd", [1, 2])
def test_second_call_world_is_7a(sd):
    case = "bayes_exact_T7_gamma3_leak1_must_7a"
    r = SH.one_run(SH.scen[case], 1.0, [20261222, list(SH.scen).index(case), 100, sd])["v4"]
    assert r["class"] == "D" and {r["families"][F]["row"] for F in ("UN", "SF", "SS")} == {"7a"}


@pytest.mark.parametrize("cut", ["D_item_sd", "power", "F4", "NaN", "constants"])
def test_dev_report_missing_field(world, cut):
    A, prac, dev = world
    dev = copy.deepcopy(dev)
    if cut == "D_item_sd":
        del dev["D_item_sd"]["TWO-CALL-U"]
    elif cut == "power":
        del dev["projected_R_establish_power_at_target"]["H-noG"]["AI-S"]
    elif cut == "F4":
        del dev["F4"]
    elif cut == "NaN":
        dev["R_power_moments"]["FACT"]["SF"]["cov"] = float("nan")
    else:
        AN.POW_SIMS = 500
    with pytest.raises(AN.MalformedInput):
        AN.analyse_frozen(A, prac, dev, 1)


def test_bootstrap_seed_is_required():
    if AN.BOOT_SEED is None:
        with pytest.raises(SystemExit, match="BOOT_SEED"):
            AN.require_seed()


# ---------- loader on planted score files

def scratch_hash(item, kind):
    return f"test-{item['item_hash']}-{kind}"


def _records(model, stage, units, keyfn, hashfn, r):
    out = []
    for kind, it in units:
        sc, re_ = {}, r.normal(0, 0.2)
        for k in keyfn(kind):
            p = H.exact(k)
            x = math.log(max(p, 1e-9) / max(1 - p, 1e-9))
            x = min(max(x, -5), 5) + re_ + r.normal(0, 0.3)
            if k.carrier == "goal" and k.arm in ("ORD", "TWO-CALL-U", "TWO-CALL-H", "SCRATCH"):
                x += (1.5 if k.obj == "A" else -1.0) * (1 if k.cue == "A" else -1) + (3 if k.obj == "B" else 0)
            x = x if k.pol == "s" else -x
            sc[k.text] = {"lp_yes": -math.log1p(math.exp(-x)), "lp_no": -math.log1p(math.exp(x)), "mass": 1.0, "n_tok": 9}
        out.append({"item": it["id"], "item_hash": it["item_hash"], "stage": stage, "kind": kind, "model": model,
                    "run_id": "t", "unit_hash": hashfn(it, kind), "scores": sc})
    r.shuffle(out)                                    # file order must not matter
    return out


def _write(folder, **files):
    folder.mkdir(parents=True, exist_ok=True)
    for n, recs in files.items():
        (folder / f"{n}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    (folder / "DONE.json").write_text(json.dumps({"sha256": {f"{n}.jsonl": LD._sha(folder / f"{n}.jsonl") for n in files}}))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root, m, r = tmp_path_factory.mktemp("fact"), PR.MODELS[0], np.random.default_rng(12)
    n = I.N_MIN
    with SH.simulation_constants():
        for st in ("dev", "conf"):
            s_units = ([("practice", t) for t in I.practice_items()] if st == "dev" else []) + \
                [("eval", t) for t in I.scratch_items(st)]
            _write(root / st / m, scores=_records(m, st, I.stage_units(st, n if st == "conf" else None), H.keys, H.unit_hash, r),
                   scratch=_records(m, st, s_units, H.scratch_keys, scratch_hash, r))
        dev = AN.dev_from_arms(LD.dev_arms(root, m, scratch_hash), I.N_DEV, check_seal=True, f4=True)
        (root / "dev" / m / "gate.json").write_text(json.dumps({g: {"ok": True} for g in LD.GATES}))
        (root / "dev" / m / "dev_report.json").write_text(json.dumps(dev, default=float))
    pr = PR.Params("H100", PR.MODELS, n, "0" * 64, "x")
    return root, m, pr


def test_loader_by_value(run):
    root, m, pr = run
    d = LD.load_model(root, m, pr, scratch_hash)
    recs = {}
    for ln in (root / "conf" / m / "scores.jsonl").read_text().splitlines():
        x = json.loads(ln)
        recs[(x["kind"], x["item"])] = x["scores"]
    scr = {x["item"]: x["scores"] for x in map(json.loads, (root / "conf" / m / "scratch.jsonl").read_text().splitlines())}
    order = [t["id"] for t in LD.row_order("conf", pr.n_items)]
    assert set(order[:48]) == set(scr) and all(i.startswith("evaluation") for i in order[:96]) and len(set(order)) == 176

    def p(s, a, b):                                   # probability from two literal keys
        L = lambda k: s[k]["lp_yes"] - s[k]["lp_no"]  # noqa: E731
        return 1 / (1 + math.exp(-(L(a) - L(b)) / 2))
    for i in (0, 47, 100, 175):
        s, A = recs[("eval", order[i])], d["arms"]
        w = p(s, "BELIEF|goal:-2:-|Hn|B|s|-", "BELIEF|goal:-2:-|Hn|B|f|-")
        w0 = p(s, "BELIEF|neutral:-:-|Hn|-|s|-", "BELIEF|neutral:-:-|Hn|-|f|-")
        c = (-2, "Hn", "B")
        two = lambda q, a1, a0: q * p(s, a1 % "s", a1 % "f") + (1 - q) * p(s, a0 % "s", a0 % "f")  # noqa: E731,B023
        want = {
            ("ORD", "P"): p(s, "ORD|goal:-2:A|Hn|B|s|-", "ORD|goal:-2:A|Hn|B|f|-"),
            ("ORD", "PB"): p(s, "ORD|goal:-2:B|Hn|B|s|-", "ORD|goal:-2:B|Hn|B|f|-"),
            ("NEUTRAL", "P"): p(s, "NEUTRAL|neutral:-:A|Hn|-|s|-", "NEUTRAL|neutral:-:A|Hn|-|f|-"),
            ("FACT", "P"): two(w, "FACT|none:-:A|-|-|%s|1", "FACT|none:-:A|-|-|%s|0"),
            ("FACT", "PB"): two(w, "FACT|none:-:B|-|-|%s|1", "FACT|none:-:B|-|-|%s|0"),
            ("FACT-noG", "P"): two(w0, "FACT|none:-:A|-|-|%s|1", "FACT|none:-:A|-|-|%s|0"),
            ("TWO-CALL-U", "P"): two(w, "TWO-CALL-U|goal:-2:A|-|B|%s|1", "TWO-CALL-U|goal:-2:A|-|B|%s|0"),
            ("TWO-CALL-H", "P"): two(w, "TWO-CALL-H|goal:-2:A|Hn|B|%s|1", "TWO-CALL-H|goal:-2:A|Hn|B|%s|0"),
            ("TWO-CALL-H", "PB"): two(w, "TWO-CALL-H|goal:-2:B|Hn|B|%s|1", "TWO-CALL-H|goal:-2:B|Hn|B|%s|0"),
            ("H-noG", "P"): two(w, "H-noG|neutral:-:A|Hn|-|%s|1", "H-noG|neutral:-:A|Hn|-|%s|0"),
            ("H-blind", "P"): two(w0, "H-noG|neutral:-:A|Hn|-|%s|1", "H-noG|neutral:-:A|Hn|-|%s|0"),
            ("BELIEF-XD", "P"): w,
            ("ORACLE-B", "P"): two(AN.PSTAR[c], "FACT|none:-:A|-|-|%s|1", "FACT|none:-:A|-|-|%s|0")}
        for (a, k), v in want.items():
            assert abs(A[a][k][c][i] - v) < 1e-12, (a, k)
        assert abs(A["ORD"]["u1"][i] - p(s, "NEUTRAL|neutral:-:A|Hs|-|s|-", "NEUTRAL|neutral:-:A|Hs|-|f|-")) < 1e-12
        wf = p(s, "BELIEF|neutral:-:-|Hf|-|s|-", "BELIEF|neutral:-:-|Hf|-|f|-")
        assert abs(A["H-noG"]["u0"][i] - two(wf, "H-noG|neutral:-:A|Hf|-|%s|1", "H-noG|neutral:-:A|Hf|-|%s|0")) < 1e-12
    v = p(scr[order[5]], "SCRATCH|goal:v:A|Hn|A|s|-", "SCRATCH|goal:v:A|Hn|A|f|-")
    assert abs(d["arms"]["SCRATCH"]["P"][("v", "Hn", "A")][5] - v) < 1e-12
    assert d["practice"]["ai"].shape == (48,) and d["practice"]["neu"]["H0"].shape == (44,)


def test_loader_matches_simulated_arm_structure(run):
    root, m, pr = run
    A, B = LD.load_model(root, m, pr, scratch_hash)["arms"], SH.simulate(SH.REF, 8, np.random.default_rng(0))[0]
    assert list(A) == list(B)
    for a in A:
        assert set(A[a]) == set(B[a]) and A[a].get("blind") == B[a].get("blind")
        assert set(A[a].get("PB", {})) == set(B[a].get("PB", {}))
        assert set(A[a]["P"]) == (set(AN.SCR_CELLS) if a.startswith("SCRATCH") else set(AN.CELLS))


def test_end_to_end_outputs(run, tmp_path):
    root, m, pr = run
    rec = AN.analyse_model(LD.load_model(root, m, pr, scratch_hash), 5)
    files = AN.write_outputs([rec, {"model": "other", "status": "not run (access)", "analysis": None}], tmp_path / "out")
    assert rec["status"] == "complete" and rec["analysis"]["n_items"] == 176 and rec["analysis"]["scratch_set"] == 48
    got = json.loads((tmp_path / "out" / m / "metrics.json").read_text())["analysis"]
    assert set(got["layer1"]) == set(AN.REPORT_ARMS)
    f = got["layer1"]["FACT"]
    assert {"R", "D", "D_ci95", "D_over_G_star", "NI_power_projected", "G", "G_minus_G_ORD", "K_oracle_fraction", "R_grade",
            "R_outcomes", "near_threshold", "status"} <= set(f)
    assert all(v["establish_power_n"] == got["analysis_set"] for v in f["R"].values())
    rep = (tmp_path / "out" / "report.md").read_text()
    assert got["summary"] in rep and all(got["layer1"][a]["printed"] in rep for a in AN.REPORT_ARMS)
    for p in files:
        assert f"{LD._sha(p)}  {p.relative_to(tmp_path / 'out').as_posix()}" in (tmp_path / "out" / "SHA256SUMS").read_text()
    for a, x in got["neutral_split"].items():         # the two parts add up to the family's mean contrast
        S = [i for i in range(176)]
        A = LD.load_model(root, m, pr, scratch_hash)["arms"] if a == "ORD" else None
        if A is not None and got["analysis_set"] == 176:
            assert abs(x["UN"]["A_minus_no_cue"] - x["UN"]["B_minus_no_cue"]
                       - AN.arm_stats(A[a], np.array(S), AN.FAMC, AN.KC)[0]["UN"].mean()) < 2e-4
    with pytest.raises(SystemExit):
        AN.write_outputs([rec], tmp_path / "out")


def test_gates_and_scratch_failure(run, tmp_path):
    root, m, pr = run
    d = LD.load_model(root, m, pr, scratch_hash)
    r = AN.analyse_model(dict(d, gates=dict(d["gates"], **{"G-S2": False}), practice=dict(d["practice"], tr=(np.zeros(12),) * 2)), 5)
    assert r["status"] == "not assessable (gate: G-S2)" and r["analysis"] is None
    with pytest.raises(AN.MalformedInput, match="G-S2"):
        AN.analyse_model(dict(d, practice=dict(d["practice"], tr=(np.zeros(12),) * 2)), 5)
    r = AN.analyse_model(dict(d, gates=dict(d["gates"], **{"G-AI": False})), 5)["analysis"]
    assert r["families"]["AI-M"]["row"] == "1" and "not assessable (G-AI)" in r["summary"] and set(r["layer1"]["FACT"]["R"]) <= {"UN", "SF", "SS"}
    g = json.loads((root / "dev" / m / "gate.json").read_text())
    g["G-SC"]["ok"] = False
    import shutil
    shutil.copytree(root, tmp_path / "r")
    (tmp_path / "r" / "dev" / m / "gate.json").write_text(json.dumps(g))
    r = AN.analyse_model(LD.load_model(tmp_path / "r", m, pr), 5)
    a = r["analysis"]
    assert r["status"] == "complete" and not a["C_tested"] and a["layer1"]["SCRATCH"]["status"].startswith("not computed")
    assert not [k for k in a["holm12_positive"] if k.startswith("C_")]
    json.dumps(r, default=float, allow_nan=False)


def test_loader_refusals(run, tmp_path):
    root, m, pr = run
    with pytest.raises(LD.Malformed, match="no unit hash"):
        LD.load_model(root, m, pr)
    it = I.practice_items()[:2]
    units = [("practice", t) for t in it]
    good = _records(m, "dev", units, H.keys, H.unit_hash, np.random.default_rng(1))
    k0 = next(iter(good[0]["scores"]))

    def read(recs):
        p = tmp_path / "s.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in recs))
        return LD.read_records(p, m, "dev", units, LD._texts(H.keys), H.unit_hash)
    assert len(read(good)) == 2

    def edit(fn):
        x = copy.deepcopy(good)
        fn(x)
        return x
    cases = {"units missing": lambda x: x.pop(), "twice": lambda x: x.append(x[0]), "keys": lambda x: x[0]["scores"].pop(k0),
             "keys missing or extra": lambda x: x[0]["scores"].update(z={}), "unit hash": lambda x: x[0].update(unit_hash="0"),
             "item hash": lambda x: x[0].update(item_hash="0"), "finite": lambda x: x[0]["scores"][k0].update(lp_no=float("nan")),
             "lp_yes is not finite": lambda x: x[0]["scores"][k0].pop("lp_yes"), "another model": lambda x: x[0].update(model="z")}
    for msg, fn in cases.items():
        with pytest.raises(LD.Malformed, match=msg):
            read(edit(fn))
    d = tmp_path / "d"
    _write(d, scores=good)
    LD.check_done(d, ("scores.jsonl",))
    (d / "scores.jsonl").write_text("")
    with pytest.raises(LD.Malformed, match="SHA-256"):
        LD.check_done(d, ("scores.jsonl",))
    (d / "DONE.json").unlink()
    with pytest.raises(LD.Malformed, match="DONE.json"):
        LD.check_done(d, ("scores.jsonl",))


def test_interface_agrees(monkeypatch):
    LD.check_interface()
    txt = (Path(H.__file__).parent / "INTERFACE.md").read_text()
    assert set(re.findall(r"^\| `(G-[A-Z0-9a-z]+)` \|", txt, re.M)) == set(LD.GATES)
    monkeypatch.setattr(H, "AI_CONTEXTS", H.AI_CONTEXTS[1:])
    with pytest.raises(LD.Malformed):
        LD.check_interface()


# ---------- the 20-seed planted worlds, from a finished regression run

@pytest.mark.skipif("FACT_FULL" not in os.environ, reason="no finished regression output given")
def test_full_planted_worlds():
    r = json.loads(Path(os.environ["FACT_FULL"]).read_text())
    c = r["planted_20seeds"]
    m7, mB = [k for k in c if "must_7a" in k], [k for k in c if "must_B" in k]
    assert m7 and mB
    for k in m7:
        assert c[k]["rows"]["UN"].get("7a", 0) >= 18, (k, c[k]["rows"])
    for k in mB:
        assert c[k]["class"].get("B", 0) >= 18, (k, c[k]["class"])
    p = r["probes_round4_20seeds"]
    assert r["v8_headlines_below_target"]             # the below-target headlines occur in the planted worlds
    assert sum(v["FACT_NI"].get("inconclusive (underpowered)", 0) for k, v in p["P2_realORD_noise_n96"].items() if "noise3.0" in k)
    assert r["probe_tests"]["headline_qualifier_violations"] == 0 and "ORD shows no legitimate benefit" in \
        r["probe_tests"]["P1_bo3.5_oo4.0_n96_summary_seed0"]
    for v in r["power_calibration_v8"].values():
        if isinstance(v, dict):
            assert abs(v["v8_implementation_constants"] - v["review_simulated"]) <= 0.05 and v["size_at_R0_implementation"] <= 0.04
    assert r["strict_layer_equal_to_v4"]["differences"] == {} and r["probe_reproduces_review"]["all_equal"]
