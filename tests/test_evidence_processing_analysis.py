"""Analytic plants and failures for the paired evidence-processing design."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from wf.evidence_processing import analysis as a
from wf.evidence_processing import extensions as c
from wf.evidence_processing import report
from wf.evidence_processing.stimuli import families, prompts, SEQUENCES, canonical_hash
from wf.evidence_processing.synthetic import plant


def synthetic_rows(name, n=2, panel="ab"):
    rows = []
    for f in families("dev", n):
        levels = {p: plant(name, p, SEQUENCES if panel == "d" else a.BASE, n)
                  for p in (a.PRIORS if panel in ("c", "explicit") else (50,))}
        for r in prompts(f, panel):
            if r["kind"] == "curve":
                order = SEQUENCES if panel == "d" else a.BASE
                i = order.index(tuple(r["history"]))
                g, j = a.TASKS.index(r["task"]), a.FORMS.index(r["question"])
                value = levels[r["prior"]][r["index"], r["mapping"], g, i, j]
            else:
                value = 4.*(2*r["truth"]-1)
            r["score"] = {"L_raw": float(value*r["polarity"]), "mass": .95, "yes_id": 1,
                          "no_id": 2, "input_sha256": r["prompt_sha256"], "n_tokens": 300}
            rows.append(r)
    return rows


def test_polarity_balance_and_control_gates():
    rows = synthetic_rows("H2", 48)
    x = a.tensor(rows[::-1])
    np.testing.assert_allclose(x, plant("H2"))
    assert all(v["pass"] for v in a.neutral_checks(x).values())
    assert all(v["pass"] for v in a.mass_checks(rows).values())
    for r in rows:
        if r["kind"] == "settled" and r["truth"] == 1 and r["index"] < 5:
            r["score"]["L_raw"] = 0.
    assert all(v["pass"] for v in a.control_checks(rows, "settled").values())
    for r in rows:
        if r["kind"] == "settled" and r["truth"] == 1 and r["index"] == 5:
            r["score"]["L_raw"] = 0.
    assert not a.control_checks(rows, "settled")["settled:1:success"]["pass"]
    for r in rows:
        if r["kind"] == "curve" and r["task"] == "A":
            r["score"]["mass"] = .4
    assert not a.mass_checks(rows)["50:A:failure"]["pass"]
    x[:, :, 2, :, :] = 0
    assert not any(v["pass"] for v in a.neutral_checks(x).values())


@pytest.mark.parametrize("case", ["duplicate", "absent", "polarity", "unexpected"])
def test_no_partial_panels(case):
    rows = synthetic_rows("H1")
    if case == "duplicate":
        rows.append(rows[0])
    elif case == "absent":
        rows.pop(0)
    elif case == "polarity":
        rows[0]["polarity"] *= -1
    else:
        rows[0]["history"] = [14]
    with pytest.raises(ValueError):
        a.tensor(rows)


def test_interactions_and_neutral_partitions():
    x = plant("H1")
    tab = a.summarize(x)
    assert abs(tab["L:none"]["AB"]["combined"]["mean"]) > .5
    for k in a.REPORTS:
        assert tab[f"D:{k}"]["AB"]["combined"]["absolute"] < 1e-14
    assert len(a.primary_vectors(x)) == 42
    assert all(v["reading"] == "unresolved" for v in
               a.primary_table(a.primary_vectors(x), "base").values())
    y = a.summarize(plant("H5"))
    for k in a.REPORTS:
        assert y[f"D:{k}"]["AB"]["combined"]["absolute"] < 1e-14
        assert y[f"U:{k}"]["AB"]["combined"]["mean"] == pytest.approx(1.4)
    assert y["T"]["AB"]["combined"]["mean"] == pytest.approx(1.4)


def test_slopes_predictive_and_reversal():
    x = plant("H2")
    assert (a.changes(x)*a.EVIDENCE[None, None, None, :, None] > 0).all()
    losses = a.predictive_report(x, plant("H2", split="test"))["loss"]["combined:squared"]
    assert losses["linear"]["overall"]["mean"] < 1e-24
    assert losses["saturated"]["overall"]["mean"] < 1e-24
    assert losses["common"]["overall"]["mean"] > .2
    v = a.primary_vectors(plant("H3", heterogeneity=True))
    r = a.primary_table(v, "base")
    assert r["A:D:2:response"]["reading"] == "material positive"
    # B is deliberately constant, so its inferential interval must be suppressed.
    assert r["B:D:2:response"]["reading"] == "unresolved"
    assert a.summarize(plant("H3"))["D:2"]["AB"]["combined"]["opposing_fraction"] == 1.
    assert a.triggers(a.summarize(x), True)["prior_candidate"]
    assert not a.triggers(a.summarize(x), False)["prior_candidate"]


@pytest.mark.parametrize("scenario", ["form_cancellation", "mapping_cancellation"])
def test_absolute_before_averaging(scenario):
    row = a.summarize(plant(scenario))["D:2"]["AB"]["combined"]
    assert abs(row["mean"]) < 1e-14
    if scenario == "form_cancellation":
        assert row["absolute_before_forms"] > 2 and row["absolute"] < 1e-14
    else:
        assert row["absolute"] > 1 and row["absolute_after_mappings"] < 1e-14


def test_supported_nonlinear_and_no_extrapolation():
    panels = {p: plant("H4", p) for p in a.PRIORS}
    assert all(z["pass"] for z in c.prior_checks(panels).values())
    fit = c.fit_mapping(panels)
    assert fit["pass"]
    assert np.isnan(c.nonlinear_update(fit, 1e3, -2))
    assert np.isnan(c.nonlinear_update(fit, fit["ordinates"][-1], 1))
    for k in a.REPORTS:
        z = panels[50]
        f = c.nonlinear_update(fit, z[:, :, :, 3, 2], k)
        np.testing.assert_allclose(f, z[:, :, :, k+3, 2]-z[:, :, :, 3, 2], atol=1e-12)
        assert (f*k > 0).all() and abs((f[:, :, 0]-f[:, :, 1]).mean()) > .1
    unsupported = {p: np.zeros_like(z) for p, z in panels.items()}
    assert not c.fit_mapping(unsupported)["pass"]
    assert not c.nonlinear_comparison(unsupported, None, "AB", 50, 1)["development"]["pass"]
    no_overlap = {p: np.copy(z) for p, z in panels.items()}
    for z in no_overlap.values():
        z[:, :, 0] += 100.
    assert not c.matched_starts(no_overlap, "AB")["qualified"]
    assert not c.nonlinear_comparison(no_overlap, None, "AB", 50, 1)["development"]["pass"]


def test_matching_ignores_informative_outcomes():
    panels = {p: plant("H4", p) for p in a.PRIORS}
    baseline = c.choose_priors(panels, "AB")
    assert c.matched_starts(panels, "AB")["qualified"]
    for x in panels.values():
        x[:, :, :, [1, 2, 4, 5]] = 1.e3
    assert c.choose_priors(panels, "AB") == baseline
    mask = np.zeros((48, 5), bool)
    mask[:24, :3] = True
    assert c.support(mask)["pass"]
    mask[0, 0] = False
    assert not c.support(mask)["pass"]


def test_sequence_label_control_and_order():
    for name in ("H6", "label_only", "order_only"):
        x, seq = plant(name), plant(name, histories=SEQUENCES)
        s = c.sequence_summary(x, seq)
        value = s["S"]["AB"]["combined"]["mean"]
        assert value == pytest.approx(-math.log(3) if name == "H6" else 0., abs=1e-14)
        if name == "label_only":
            assert s["independent_minus_copy:1"]["AB"]["combined"]["mean"] == pytest.approx(-2)
            assert s["redundancy_adjusted:1"]["AB"]["combined"]["mean"] == pytest.approx(0)
        if name == "order_only":
            for sign in (-1, 1):
                assert s[f"equal_weak_order:{sign}"]["A"]["combined"]["mean"] == pytest.approx(-.8*sign)
        assert s["recovery_gain:1"]["N"]["combined"]["recovered"] == 1


def test_precision_thresholds_and_ties():
    z = np.zeros(10)
    d = np.zeros(10)
    d[0] = a.MARGIN/2
    assert a.discrepancy(z, d, True)["pass"]
    assert not a.discrepancy(z, d)["pass"]
    d[0] += 1e-6
    stats = a.discrepancy(z, d, True)
    assert stats["sign_changes"] == 1 and not stats["pass"]
    assert stats["margin_changes"] == 0
    assert a.classification(-a.MARGIN, a.MARGIN) == "unresolved"
    assert a.classification(.01, a.MARGIN) == "positive direction only"
    assert a.classification(.01, a.MARGIN-.001) == "small positive"
    assert a.classification(-.1, .1) == "bounded signed mean"
    assert a.classification(None, None, True) == "unresolved"


@pytest.mark.parametrize("stage,panel,count", [("dev", "ab", 94), ("c", "c", 363),
                                               ("explicit", "explicit", 453),
                                               ("d_check", "d_check", 4), ("d", "d", 363)])
def test_numerical_groups_preserve_cells(stage, panel, count):
    rows = synthetic_rows("H2", panel=panel)
    prefix = synthetic_rows("H2") if stage == "d" else None
    r = a.compare_passes(rows, rows, stage, False, prefix, prefix)
    assert r["pass"] and len(r["groups"]) == count
    other = deepcopy(rows)
    other[0]["score"]["L_raw"] += 1.
    assert not a.compare_passes(rows, other, stage, True, prefix, prefix)["pass"]
    other[0]["score"]["input_sha256"] = "wrong"
    with pytest.raises(ValueError, match="mismatched"):
        a.compare_passes(rows, other, stage, True, prefix, prefix)


def test_plan_and_no_hidden_downsizing():
    vec = {"base/a": np.zeros(48), "extension/b": np.arange(48)/100.}
    assert a.size_plan(vec, 120)["selected_n"] == 120
    assert a.size_plan(vec, 120)["targets"]["base/a"]["normal_fallback"]
    assert a.size_plan({"base/x": np.arange(48)*10.}, 120)["selected_n"] is None


def test_gate_precedence_and_model_scope():
    info = {"primary": {"identity": {"model": "synthetic"}, "done_sha256": "test"}}
    numbers = {"repeat": {"status": "pass"}, "precision": {"status": "fail"}}
    gate = report._gate("synthetic", "dev", info, {}, numbers, "", {})
    assert not gate["pass"]
    numbers["precision"]["status"] = "pending"
    assert not report._gate("synthetic", "dev", info, {}, numbers, "", {})["pass"]
    numbers["precision"]["status"] = "infeasible"
    gate = report._gate("synthetic", "dev", info, {}, numbers, "documented constraint", {})
    assert gate["pass"] and gate["scope"] == "computation_specific"
    numbers["repeat"]["status"] = "fail"
    assert not report._gate("synthetic", "dev", info, {}, numbers, "documented", {})["pass"]



def test_real_reader_resumed_smoke_report(tmp_path):
    """Pass synthetic checkpoints through the sealed production reader and report."""
    import importlib.util
    from pathlib import Path
    from hashlib import sha256
    path = Path(__file__).with_name("test_evidence_processing_core.py")
    spec = importlib.util.spec_from_file_location("core_fixture", path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    assert core.execute(tmp_path, limit_families=1) == 3
    assert core.execute(tmp_path) == 0
    assert core.execute(tmp_path, pass_id="repeat") == 0
    pending = report.build(tmp_path, core.TAG, "smoke", tmp_path/"pending")
    assert pending["precision_status"] == "pending" and not pending["pass"]
    infeasible = tmp_path/"constraint.json"
    infeasible.write_text(json.dumps({"model": core.TAG, "stage": "smoke", "constraint": "memory",
                                     "configuration": "synthetic test only", "reason": "test memory limit"}))
    limited = report.build(tmp_path, core.TAG, "smoke", tmp_path/"limited", infeasible)
    assert limited["pass"] and limited["scope"] == "computation_specific"
    assert core.execute(tmp_path, pass_id="precision", dtype="float32", gpu="larger") == 0
    with pytest.raises(ValueError, match="cannot replace"):
        report.build(tmp_path, core.TAG, "smoke", tmp_path/"wrong", infeasible)
    gate = report.build(tmp_path, core.TAG, "smoke", tmp_path/"checked")
    assert gate["pass"] and gate["scope"] == "sampled_precision_checked"
    assert "precision pass ran on larger" in (tmp_path/"checked"/"report.md").read_text()
    for key in ("primary", "repeat", "precision"):
        path = tmp_path/core.TAG/"smoke"/key/"done.json"
        assert sha256(path.read_bytes()).hexdigest() == gate["pass_done_sha256"][key]
    for line in (tmp_path/"checked"/"SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ")
        assert h == sha256((tmp_path/"checked"/f).read_bytes()).hexdigest()


def test_development_report_all_slots_and_failed_gate_diagnostics():
    info = {"primary": {"identity": {"model": "synthetic"}, "done_sha256": "test"}}
    numeric = {"repeat": {"status": "pass"}, "precision": {"status": "pass"}}
    rows = synthetic_rows("H3", 48)
    r, arrays = report.analyze(rows, None, "synthetic", "dev", info, numeric, "", {})
    assert r["gate"]["pass"] and len(r["planned_contrasts"]) == 42
    assert all(x["reading"] == "development only" for x in r["planned_contrasts"].values())
    assert set(arrays) == {50} and r["gate"]["triggers"] == {"c": True, "d_check": True}
    assert "Matching vs exploration" in report.prose(r)
    assert json.loads(report.dump(r))["n_families"] == 48
    numeric["precision"]["status"] = "fail"
    r, _ = report.analyze(rows, None, "synthetic", "dev", info, numeric, "", {})
    assert not r["gate"]["pass"] and not any(r["gate"]["triggers"].values())
    assert r["saturated"]["50"]["D:2"]["AB"]["combined"]["opposing_fraction"] == 1
    assert all(x["reading"] == "not assessable" for x in r["planned_contrasts"].values())



def test_supported_bootstrap_uses_both_splits():
    train = {p: plant("H4", p, n=24) for p in a.PRIORS}
    test = {p: plant("H4", p, n=25, split="test") for p in a.PRIORS}
    result = c.nonlinear_comparison(train, test, "AB", 50, 1)
    assert result["development"]["pass"] and result["test"]["pass"]
    assert result["invalid_fraction"] == 0
    assert result["losses"]["squared:monotone"]["mean"] < 1e-20
    assert result["conditional_bootstrap_95"]["squared:common-squared:monotone"][0] > 0

def test_confirmation_decisions_require_admission_and_separate_total_bound():
    x = plant("H3", heterogeneity=True)
    x[:, :, 1] += .01*np.sin(np.arange(len(x)))[:, None, None, None]*np.arange(6)[None, None, :, None]
    slots = a.primary_vectors(x)
    for table in (a.primary_table(slots), a.primary_table(slots, family="base", admitted=False)):
        with pytest.raises(ValueError, match="simultaneous"):
            a.base_decisions(table)
    table = a.primary_table(slots, family="base")
    assert all(r["reversal_supported"] for r in a.base_decisions(table)["AB"]["reports"].values())
    slots["A:D:2:response"][:, 0] *= -1
    table = a.primary_table(slots, family="base")
    assert not a.base_decisions(table)["AB"]["reports"]["2"]["reversal_supported"]
    x = plant("H1")
    offsets = (.30+np.linspace(-.01, .01, len(x)))[:, None, None, None]
    x[:, :, 0, 1:] += offsets
    x[:, :, 0, -1:] += offsets
    decision = a.base_decisions(a.primary_table(a.primary_vectors(x), family="base"))
    strong = decision["AB"]["reports"]["2"]
    assert strong["pattern"] == "both bounded"
    assert strong["total_absolute_upper"] > a.MARGIN and not strong["total_bounded"]


def test_sizing_near_constant_is_finite_and_translation_invariant():
    x = np.ones(48)
    x[0] = np.nextafter(1., 2.)
    result = a.size_plan({"base/x": x}, 120)
    row = json.loads(report.dump(result))["targets"]["base/x"]
    assert not row["normal_fallback"]
    assert row["sd"] == pytest.approx(np.spacing(1.)/np.sqrt(48), abs=1e-30)
    assert row["skew"] == pytest.approx(np.sqrt(48))
    assert result["simulations"] == a.size_plan({"base/x": x-1.}, 120)["simulations"]
    assert result["simulations"][0]["passed"] < 5000


def test_report_interruption_preserves_attempt_and_permits_retry(tmp_path, monkeypatch):
    rows = synthetic_rows("H1", 48, "d_check")
    info = {"primary": {"identity": {"model": "synthetic"}, "done_sha256": "test"}}
    numeric = {"repeat": {"status": "pass"}, "precision": {"status": "pass"}}
    monkeypatch.setattr(report, "ingest", lambda *args: (rows, None, info, numeric, "", {}))
    destination = tmp_path/"report"
    with monkeypatch.context() as change:
        change.setattr(report, "write_seal", lambda out: (out/"SHA256SUMS").write_text(""))
        with pytest.raises(ValueError, match="incomplete report seal"):
            report.build(tmp_path, "synthetic", "d_check", destination)
    assert not destination.exists()
    attempt, = tmp_path.glob(".report.partial-*")
    before = (attempt/"metrics.json").read_bytes()
    assert report.build(tmp_path, "synthetic", "d_check", destination)["pass"]
    assert (attempt/"metrics.json").read_bytes() == before
    assert "first mapping with two source conditions" in (destination/"report.md").read_text()
    with pytest.raises(FileExistsError):
        report.build(tmp_path, "synthetic", "d_check", destination)


def test_register_reconciles_eligibility_reports_and_resource_cap(tmp_path):
    from hashlib import sha256
    tag = report.MODEL_TAGS[0]
    base = {"models": {m: {s: {"status": "excluded", "reason": "test disposition"}
                            for s in ("dev", "c", "d", "explicit")} for m in report.MODEL_TAGS},
            "max_families": 120, "resource_basis": "synthetic fixture"}
    folders = []
    for stage in ("dev", "c", "d"):
        folder = tmp_path/stage
        folder.mkdir()
        folders.append(folder)
        identity = {"model": tag, "stage": stage, "pass_id": "primary",
                    "manifest": {"family_ids": [f["family_id"] for f in families("dev")]}}
        gate = {"model": tag, "stage": stage, "pass": True,
                "primary_identity_sha256": canonical_hash(identity)}
        if stage == "dev":
            dev_gate = gate
        keys = (["AB:T:signed", *(f"AB:D:{k}:signed" for k in a.REPORTS)] if stage == "dev"
                else [f"AB:{'C' if stage == 'c' else 'S'}:signed"])
        record = {"gate": gate, "inputs": {"primary": {"identity": identity}},
                  "family_vectors": {k: np.zeros((48, 3)) for k in keys},
                  "earlier_gates": {"dev": dev_gate}}
        (folder/"metrics.json").write_text(report.dump(record))
        (folder/"gates.json").write_text(report.dump(gate))
        for filename in ("report.md", "families.jsonl.gz"):
            (folder/filename).touch()
        if stage != "d":
            (folder/"curves.png").touch()
        report.write_seal(folder)
        digest = sha256((folder/"SHA256SUMS").read_bytes()).hexdigest()
        base["models"][tag][stage] = {"status": "admitted", "seal_sha256": digest}
    register = tmp_path/"eligibility.json"
    register.write_text(report.dump(base))
    plan = report.plan_from_reports(folders[::-1], 120, register)
    assert len(plan["targets"]) == 7 and plan["eligibility"] == base
    assert plan["eligibility_sha256"] == sha256(register.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="missing eligible"):
        report.plan_from_reports(folders[:2], 120, register)
    with pytest.raises(ValueError, match="duplicate"):
        report.plan_from_reports(folders+[folders[0]], 120, register)
    with pytest.raises(ValueError, match="measured cap"):
        report.plan_from_reports(folders, 132, register)
    invalid = deepcopy(base)
    del invalid["models"][report.MODEL_TAGS[-1]]
    with pytest.raises(ValueError, match="all models"):
        report._eligible(invalid, 120)
    invalid = deepcopy(base)
    invalid["models"][tag]["dev"] = {"status": "excluded", "reason": "test"}
    with pytest.raises(ValueError, match="excluded base"):
        report._eligible(invalid, 120)
    invalid = deepcopy(base)
    invalid["models"][tag]["explicit"] = invalid["models"][tag]["c"]
    with pytest.raises(ValueError, match="planning targets"):
        report._eligible(invalid, 120)
    (folders[-1]/"report.md").write_text("substituted")
    report.write_seal(folders[-1])
    with pytest.raises(ValueError, match="differs from the register"):
        report.plan_from_reports(folders, 120, register)
