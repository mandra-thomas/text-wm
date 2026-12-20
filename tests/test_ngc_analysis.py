"""NGC4666 analysis on planted mock scores (design EXP2, section 11 "Analysis on planted mock scores",
"Deliberate bugs: a mis-signed contrast" and "Recompute"), and the reading rules of section 8.

The full reading rates (200 datasets per model and planted truth) and the expected half-widths are computed by
scripts/ngc_mock_rates.py into notes/research/paperA_cpu/designs/EXP2_mock/NGC4666_mock_rates.json; the tests check
that file against the design's required behaviour and re-run a small number of datasets live.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.ngc import analysis as An
from wf.research.ngc import mock as M
from wf.research.ngc.params import ALL_CONDITIONS, READOUTS, Params

ROOT = Path(__file__).resolve().parents[1]
RATES = ROOT / "notes" / "research" / "paperA_cpu" / "designs" / "EXP2_mock" / "NGC4666_mock_rates.json"
MODELS = ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "ministral3-8b-it")
BOUNDS = (-0.25, 0.25, 0.75, 1.25)
LEVEL = 1 - 0.05 / 3
PARAMS = Params(100.0, "included", "plain_only", BOUNDS, {m: LEVEL for m in MODELS}, "test")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load("ngc_mock_rates", "scripts/ngc_mock_rates.py")
RC = _load("ngc_recompute", "scripts/ngc_recompute.py")


# ---------------- the required behaviour, as a function of one dataset's readings ----------------

def meets(case: str, res: dict, readout: str) -> bool:
    r = res["readouts"][readout]
    if case == "full_and_zero":
        return r["role"] == "about zero" and r["assert_share"] == "full"
    if case == "role_half":
        return r["role"] == "partial"
    if case == "role_minus_half":
        return r["role"] == "reversed"
    if case == "G_zero":
        return (not r["G3_pass"]) and r["role"] == "share not readable"
    if case == "split_same":
        return r["split_G_vs_neutral"] == "same direction"
    raise KeyError(case)


@pytest.mark.parametrize("model", MODELS)
def test_planted_readings_live(model):
    """A few datasets per planted truth, live (the 200-dataset rates are checked from the stored file below)."""
    for case in ("full_and_zero", "role_half", "role_minus_half", "G_zero", "split_same"):
        for seed in range(3):
            res = S.one_dataset(model, case, 500 + seed)
            for ro in READOUTS:
                if case == "role_half":
                    assert res["readouts"][ro]["role"] != "about zero"
                if case in ("G_zero", "split_same", "role_minus_half"):
                    assert meets(case, res, ro), (model, case, ro, res)
    res = S.one_dataset(model, "readouts_differ", 600)
    assert res["role_robustness"] == "readout-dependent", res


def test_stored_rates_never_about_zero_and_always_flag_the_reference_rule():
    d = json.loads(RATES.read_text())
    for m in MODELS:
        for ro in READOUTS:
            rt = d["rates"][m]
            n = rt["G_zero"]["n_datasets"]
            assert rt["role_half"][ro]["role"].get("about zero", 0) == 0, (m, ro)
            assert rt["G_zero"][ro]["role"] == {"share not readable": n}
            assert rt["split_same"][ro]["split_G_vs_neutral"] == {"same direction": n}


MINISTRAL_SHORTFALL = ("Revision 4 (owner decision, 2026-12-20, before any score): Ministral-3-8B is excluded from the run "
                       "on precision grounds. Under the calibrated mock (clarification 8) it misses the section 11 rate "
                       "of 95% for 'full' at a planted assertion share of 1 (two-candidate 90.0%, yes/no 94.0%), 'about "
                       "zero' at role share 0 (76.5%, 84.0%), 'reversed' at role share -0.5 (84.5%, 90.0%) and "
                       "'readout-dependent' (87.5%); its primaries' structure is borrowed from other models (see the "
                       "rates file and the design note's rates subsection). Revision 3 recorded this as a strict "
                       "expected failure; the evidence is unchanged and is now asserted exactly below.")
CORE = ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b")
# The documented shortfall (rates file SHA-256 df9aec43...7edf40): (readout, case, key, reading, rate).
MINISTRAL_EXPECTED_SHORTFALL = [
    ("cand", "full_and_zero", "role", "about zero", 0.765), ("cand", "full_and_zero", "assert_share", "full", 0.900),
    ("cand", "role_minus_half", "role", "reversed", 0.845),
    ("yn", "full_and_zero", "role", "about zero", 0.840), ("yn", "full_and_zero", "assert_share", "full", 0.940),
    ("yn", "role_minus_half", "role", "reversed", 0.900),
    ("both", "readouts_differ", "robustness", "readout-dependent", 0.875)]


def _shortfalls(model: str) -> list[tuple]:
    """Every section 11 rate below 95% for one model in the recorded rates file, as (readout, case, key, reading,
    rate). "role 0.5 reads partial" has no rate threshold in the design (only "never about zero") and is left out."""
    d = json.loads(RATES.read_text())
    assert d["decision_level"] == LEVEL and d["zone_bounds"] == list(BOUNDS) and d["bootstrap_B"] == 2000
    assert d["generator"].startswith("calibrated") and d["calibration_sha256"] == M.calibration_sha256()
    short = []
    rt = d["rates"][model]
    n = rt["full_and_zero"]["n_datasets"]
    assert n >= 200
    for ro in READOUTS:
        assert rt["role_half"][ro]["role"].get("about zero", 0) == 0, (model, ro)
        for case, key, want in (("full_and_zero", "role", "about zero"), ("full_and_zero", "assert_share", "full"),
                                ("role_minus_half", "role", "reversed"), ("G_zero", "role", "share not readable"),
                                ("split_same", "split_G_vs_neutral", "same direction")):
            rate = rt[case][ro][key].get(want, 0) / n
            if rate < 0.95:
                short.append((ro, case, key, want, rate))
    rate = rt["readouts_differ"]["role_robustness"].get("readout-dependent", 0) / n
    if rate < 0.95:
        short.append(("both", "readouts_differ", "robustness", "readout-dependent", rate))
    return short


@pytest.mark.parametrize("model", CORE)
def test_stored_rates_meet_the_design(model):
    """The recorded rates (section 11), per core model: >= 95% for "full"/"about zero", "reversed", the reference rule
    and "same direction"; role 0.5 never "about zero"; readouts that differ in zone read "readout-dependent" in >= 95%.
    Met by the three core models (the frozen ladder, revision 4) under the calibrated mock."""
    assert _shortfalls(model) == []


def test_ministral_rates_fall_short_hence_excluded():
    """Revision 4: the evidence for excluding Ministral-3-8B, asserted exactly (it was a strict xfail in revision 3).
    The shortfall is a property of the design's precision for that model and is reported, never tuned away; the
    exclusion is fixed in the code (FROZEN_M4 = "excluded") and Ministral is in no tier of the frozen ladder."""
    from wf.research.ngc import params as P

    got = _shortfalls("ministral3-8b-it")
    assert [g[:4] for g in got] == [e[:4] for e in MINISTRAL_EXPECTED_SHORTFALL], (got, MINISTRAL_SHORTFALL)
    assert [g[4] for g in got] == pytest.approx([e[4] for e in MINISTRAL_EXPECTED_SHORTFALL], abs=1e-12)
    assert P.FROZEN_M4 == "excluded"
    assert all(P.M4_MODEL not in models for models, _, _ in P.LADDERS[P.FROZEN_M4].values())
    assert P.LADDERS[P.FROZEN_M4][max(P.LADDERS[P.FROZEN_M4])][0] == P.CORE_MODELS


def test_half_widths_recorded_for_every_primary():
    d = json.loads(RATES.read_text())
    for m in MODELS:
        prim = {"qwen3-8b": ("role",), "llama3.1-8b": ("role",)}.get(m, ("role", "assert_share", "word_share"))
        for items in ("sample", "all"):
            for v in ("0.0", "0.5"):
                hw = d["half_widths"][m][f"{items}|{v}"]
                assert set(hw) == {f"{r}/{e}" for r in READOUTS for e in prim}
                assert all(0 < x < 2 for x in hw.values())


# ---------------- deliberate bug: a mis-signed contrast ----------------

def test_mis_signed_contrast_is_caught(monkeypatch):
    res = S.one_dataset("qwen3-8b", "role_half", 7)
    assert res["readouts"]["cand"]["role"] == "partial"
    monkeypatch.setitem(An.SHARES, "role", (("swapped_both", "real_both"), None))
    bad = S.one_dataset("qwen3-8b", "role_half", 7)
    assert bad["readouts"]["cand"]["role"] == "reversed"  # the planted-truth check fails under the bug


# ---------------- reading rules (section 8, clarification 3) ----------------

def test_zone_boundaries():
    z = [An.zone_index(x, BOUNDS) for x in (-0.2501, -0.25, 0.25, 0.2501, 0.75, 0.7501, 1.25, 1.2501)]
    assert z == [0, 1, 1, 2, 2, 3, 3, 4]
    assert An.reading([-0.25, 0.25], BOUNDS)["label"] == "about zero"
    assert An.reading([0.2, 0.3], BOUNDS) == {"kind": "two-zone", "zones": ["about zero", "partial"],
                                               "label": "about zero or partial"}
    assert An.reading([-0.3, 0.8], BOUNDS)["kind"] == "not determined"
    assert An.reading([float("nan"), 1.0], BOUNDS)["kind"] == "not determined"


def test_robustness_rules():
    dec = lambda z: {"kind": "decided", "zones": [z], "label": z}  # noqa: E731
    two = lambda a, b: {"kind": "two-zone", "zones": [a, b], "label": f"{a} or {b}"}  # noqa: E731
    na = An.status_reading("not assessable", "x")
    snr = An.status_reading("share not readable", "x")
    assert An.robustness(dec("partial"), dec("partial")) == "readout-robust"
    assert An.robustness(dec("partial"), dec("full")) == "readout-dependent"
    assert An.robustness(dec("about zero"), two("partial", "full")) == "readout-dependent"
    assert An.robustness(two("partial", "full"), dec("full")) == "robustness not determined"
    assert An.robustness(two("partial", "full"), two("partial", "full")) == "robustness not determined"
    assert An.robustness(dec("full"), {"kind": "not determined", "zones": [], "label": "nd"}) == \
        "robustness not determined"
    assert An.robustness(na, dec("full")) == An.robustness(dec("full"), snr) == "robustness not assessable"


def test_split_rules():
    assert An.split_reading([0.1, 0.5], [0.2, 0.3]) == "same direction"
    assert An.split_reading([-0.5, -0.1], [-0.3, -0.2]) == "same direction"
    assert An.split_reading([0.1, 0.5], [-0.3, -0.2]) == "opposite directions"
    assert An.split_reading([-0.1, 0.5], [0.2, 0.3]) == "only one side moves: second side"
    assert An.split_reading([-0.1, 0.5], [-0.2, 0.3]) == "not determined"


def test_multi_model_statement_needs_the_same_decided_reading():
    def res(label, kind="decided"):
        return {"stated": {"role": {"reading": label}},
                "readouts": {"cand": {"primaries": {"role": {"reading": {"kind": kind}}}}}}
    assert An.multi_model_statement({"a": res("partial"), "b": res("partial")}, "role") == "partial"
    assert An.multi_model_statement({"a": res("partial"), "b": res("full")}, "role") is None
    assert An.multi_model_statement({"a": res("partial"), "b": res(None)}, "role") is None


# ---------------- the full readout (secondary plumbing) ----------------

def test_full_readout_secondary_and_bracket():
    d = M.simulate({r: M.stored_truth("qwen3.5-9b", r, role=0.5) for r in READOUTS}, seed=11)
    tab = An.table_from_mock(d, "cand")
    out = An.analyse_readout(tab, "qwen3.5-9b", "cand", PARAMS, True, B=300, permutations=True)
    assert out["n_items"] == 1594 and out["n_games"] == 125
    assert "partial" in out["primaries"]["role"]["reading"]["zones"]  # planted 0.5 (one dataset; rates: file)
    assert out["splits"]["G_vs_neutral"]["reading"] == "same direction"
    assert set(out["splits"]) == {"G_vs_neutral", "balanced_vs_neutral", "G_vs_no_task"}
    assert {"step0", "later", "lexsem_overlap", "verb_take"} <= set(out["strata"])
    assert set(out["role_by_order"]) == {"x_first", "y_first"}
    assert {"single_assertion_pair", "both_named", "single_pair_vs_neutral"} <= set(out["bracket"])
    assert 0 < out["G"]["perm_p"] <= 1 and out["G"]["n_games"] == 125
    # the ratio is a ratio of sums on the same items
    m = np.ones(1594, bool)
    num = (tab.L["real_both"] - tab.L["swapped_both"])[m].sum()
    den = (tab.L["real"] - tab.L["swapped"])[m].sum()
    assert abs(out["primaries"]["role"]["estimate"] - num / den) < 1e-12


def test_partial_control_coverage_is_labelled():
    d = M.simulate({r: M.stored_truth("ministral3-8b-it", r) for r in READOUTS}, seed=2, control_coverage=0.6)
    out = An.analyse_readout(An.table_from_mock(d, "yn"), "ministral3-8b-it", "yn", PARAMS, False, B=200,
                             secondary=False, permutations=False)
    assert out["control_coverage"]["partial_coverage"]
    assert out["primaries"]["assert_share"]["coverage_label"] == "partial coverage"
    assert out["primaries"]["assert_share"]["n"] == int(d.meta["control"].sum())


# ---------------- independent recompute ----------------

def test_recompute_reproduces_every_primary(tmp_path):
    rows = []
    for m in ("qwen3.5-9b", "llama3.1-8b"):
        d = M.simulate({r: M.stored_truth(m, r, role=0.3) for r in READOUTS}, seed=4, control_coverage=0.9)
        rows.append((m, M.to_rows(d, m, ALL_CONDITIONS, with_successes=False)))
    metrics = {"bootstrap": {"B": 400, "seed": An.RNG_SEED}, "models": {}}
    per_item = []
    for m, rr in rows:
        metrics["models"][m] = {"readouts": {}}
        for ro in READOUTS:
            tab = An.table_from_rows(rr, ro)
            metrics["models"][m]["readouts"][ro] = An.analyse_readout(tab, m, ro, PARAMS, False, B=400,
                                                                      secondary=False, permutations=False)
        per_item += An.per_item_rows(rr, m)
    pm, pi = tmp_path / "metrics.json", tmp_path / "per_item.jsonl"
    pm.write_text(json.dumps(metrics, default=An._json_default))
    pi.write_text("".join(json.dumps(r) + "\n" for r in per_item))
    assert RC.main(["--per-item", str(pi), "--metrics", str(pm), "--with-ci"]) == 0
    # a wrong value is caught
    metrics["models"]["llama3.1-8b"]["readouts"]["yn"]["primaries"]["role"]["estimate"] += 1e-6
    pm.write_text(json.dumps(metrics, default=An._json_default))
    assert RC.main(["--per-item", str(pi), "--metrics", str(pm)]) == 1
