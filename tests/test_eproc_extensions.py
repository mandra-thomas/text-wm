"""Synthetic operational fixtures. No model loading, network, scheduler or empirical inputs."""
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

from pace import EPROC_extensions as ep
from pace import EPROC_control as ctrl
from wf.evidence_processing import report, run
from wf.evidence_processing.stimuli import canonical_hash

MODEL = "qwen3-8b"


def observed(priors=True, sequences=True, **passed):
    return {s: {"gate": {"pass": ok, "triggers": {"c": priors, "d_check": sequences}},
                "done": {"status": "qualified" if ok else "failed_gate", "gate_sha256": s}}
            for s, ok in {"smoke": True, "dev": True, **passed}.items()}


@pytest.mark.parametrize("prior,seq,panels,stage,disposition", [
    (False, True, {}, "d_check", "skipped"),
    (True, True, {}, "c", None),
    (True, True, {"c": True}, "explicit", None),
    (True, True, {"c": False}, "d_check", "failed"),
    (True, True, {"c": True, "explicit": False}, "d_check", "failed"),
    (True, True, {"c": True, "explicit": True}, "d_check", "ran"),
    (True, True, {"c": True, "explicit": True, "d_check": True}, "d", "ran"),
    (True, True, {"c": False, "d_check": False}, "source comprehension failed admission", "failed"),
    (False, False, {}, "development did not trigger source comprehension", "skipped"),
    (True, True, {"smoke": False}, "smoke failed admission", None),
    (True, True, {"dev": False}, "dev failed admission", None),
])
def test_conditional_routes(prior, seq, panels, stage, disposition):
    status, target, record = ep.route(MODEL, observed(prior, seq, **panels))
    assert status == ("ready" if stage in ep.PANELS else "complete")
    assert target == stage and (record and record["disposition"]) == disposition
    if record:
        assert record["gate_sha256"] == {k: k for k in panels if k in ("c", "explicit")}


def test_orphan_not_skipped(tmp_path):
    (tmp_path / "scores" / MODEL / "c/primary").mkdir(parents=True)
    with pytest.raises(ValueError, match="orphaned"):
        ep.admission(tmp_path, tmp_path / "work", MODEL)


def fake_performance():
    return {m: {"gpu": gpu, "outer_overhead_seconds": 50., "load_seconds": 20.,
                "weight_seconds": 5., "max_family_seconds": seconds}
            for m, gpu, seconds in [("baseline", "H100", 10.), ("precision", "H200", 40.)]}


def test_budget_accounts_for_outer_time_and_both_devices():
    perf = fake_performance()
    bench = {"gpu": "H100", "load_seconds": 25., "family_seconds": 80., "checkpoint_seconds": 0.4,
             "invocation_seconds": 600., "total_seconds": 690., "weight_seconds": 10.}
    plan = ep.project(perf, "c", bench)
    assert plan["within_site_limit"]
    assert plan["requests"]["baseline"]["raw_seconds"] >= 50 * 80 + 2 * (600 - 25 - 80)
    assert plan["requests"]["precision"]["raw_seconds"] >= 2 * 40 * 8
    perf["precision"]["max_family_seconds"] = 1e5
    assert not ep.project(perf, "c", bench)["within_site_limit"]
    with pytest.raises(ValueError, match="hardware"):
        ep.project(perf, "c", {**bench, "gpu": "H200"})


def mock_config(tmp_path):
    (tmp_path / "submissions").mkdir()
    return {"root": tmp_path / "root", "code": tmp_path / "code", "work": tmp_path,
            "digest": "a" * 64, "commit": "c" * 40, "path": tmp_path / "config.json",
            "serve": tmp_path / "gpu", "analysis_serve": tmp_path / "cpu", "cache": tmp_path / "cache"}


def test_ambiguous_submission_blocks_retry(tmp_path, monkeypatch):
    c = mock_config(tmp_path)
    monkeypatch.setattr(ep, "scheduler", lambda: (0, {}, {}))
    calls = []

    def fail(args, **kw):
        calls.append(args)
        raise subprocess.TimeoutExpired(args, 2)

    monkeypatch.setattr(ep, "output", fail)
    with pytest.raises(subprocess.TimeoutExpired):
        ep.submit(c, MODEL, "c", "benchmark", 15)
    with pytest.raises(ValueError, match="uncertain"):
        ep.submit(c, MODEL, "c", "benchmark", 15)
    assert len(calls) == 1


def test_capacity_and_retry_limits(tmp_path, monkeypatch):
    c = mock_config(tmp_path)
    accounting = {}
    monkeypatch.setattr(ep, "scheduler", lambda: (48, {}, accounting))
    assert "capacity" in ep.submit(c, MODEL, "c", "benchmark", 15)
    monkeypatch.setattr(ep, "scheduler", lambda: (10, {}, accounting))
    monkeypatch.setattr(ep, "output", lambda *a, **kw: str(100 + len(accounting)))
    name = ep.schedule_name(MODEL, "c", "benchmark")
    for i in range(3):
        assert "submitted" in ep.submit(c, MODEL, "c", "benchmark", 15)
        with pytest.raises(ValueError, match="unresolved"):
            ep.submit(c, MODEL, "c", "benchmark", 15)
        accounting[str(100 + i)] = (name, "TIMEOUT", "0:0")
    with pytest.raises(ValueError, match="three attempts"):
        ep.submit(c, MODEL, "c", "benchmark", 15)
    accounting["101"] = name, "FAILED", "1:0"
    with pytest.raises(ValueError, match="non-retryable"):
        ep.submit(c, MODEL, "c", "benchmark", 15)


def test_all_worker_paths_and_limits(tmp_path):
    c = mock_config(tmp_path)
    for panel in ep.PANELS:
        for model in run.MODEL_TAGS:
            for mode in ep.MODES:
                args, env = ep.requests(c, model, panel, mode, 60)
                assert args[-1].endswith(".sbatch")
                assert env["EPROC_SERVE_ENV"] == str(c["analysis_serve" if mode == "analysis" else "serve"])
                if mode != "analysis":
                    expected = ("H200" if mode == "precision" else "H100") if model.startswith("gemma") else "L40S"
                    assert env["EPROC_EXPECT_GPU"] == expected
    for minutes in (0, 961, 1440):
        with pytest.raises(ValueError, match="invalid request"):
            ep.submit(c, MODEL, "c", "baseline", minutes)
    with pytest.raises(ValueError, match="invalid request"):
        ep.submit(c, MODEL, "confirm", "baseline", 10)


def fake_core():
    spec = importlib.util.spec_from_file_location("core_fixture",
                                                 Path(__file__).with_name("test_evidence_processing_core.py"))
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def test_real_complete_family_timing_and_resume(tmp_path, monkeypatch):
    """Exercise the real 48-family d_check manifest, writer, token pairing and reader.

    Only the adapter and predecessor admission are stand-ins here. Other tests
    independently exercise the coordinator's gate and report binding.
    """
    core = fake_core()
    stage, gpu = "d_check", "test"
    root = tmp_path / "scores"
    decision = {"model": MODEL, "authorized": True, "stages": [stage]}
    path = ep.decision_path(tmp_path, MODEL, stage)
    ctrl.publish(path, decision)
    monkeypatch.setattr(run, "_validate_decision", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_compare_approved_path", lambda *a, **kw: None)
    original = run.execute

    def injected(*args, **kwargs):
        return original(*args, **kwargs, factory=core.Fake, preflight=core.preflight, cuda=core.Device)

    monkeypatch.setattr(run, "execute", injected)
    monkeypatch.setattr(ep.signal, "signal", lambda *a: None)
    assert ep.benchmark(tmp_path, MODEL, stage, gpu) == 3
    first = ep.first_checkpoint(tmp_path, MODEL, stage)
    assert len(list(first.parent.glob("*.json"))) == 1
    before = first.read_bytes()
    journal = tmp_path / "operations/attempts" / f"{MODEL}_{stage}_benchmark_501.tsv"
    journal.parent.mkdir(parents=True)
    journal.write_text("partial\t0\t100000000000\t3\n")
    bench = ep.benchmark_record(tmp_path, MODEL, stage, "501", 0., True)
    ctrl.publish(ep.bench_path(tmp_path, MODEL, stage), bench)
    with pytest.raises(ValueError, match="previous benchmark"):
        ep.benchmark(tmp_path, MODEL, stage, gpu)
    assert injected(root, MODEL, stage, "primary", "bfloat16", gpu, decision=path) == 0
    rows, identity, done = run.read_pass(root, MODEL, stage)
    assert len(rows) == 192 and done["n_skipped"] == 1 and done["n_scored"] == 47
    assert first.read_bytes() == before and identity["decision"] == decision
    assert ep.validate_benchmark(tmp_path, MODEL, stage) == bench
    for name, dtype in (("repeat", "bfloat16"), ("precision", "float32")):
        assert injected(root, MODEL, stage, name, dtype, gpu, decision=path) == 0
        paired, paired_identity, _ = run.read_pass(root, MODEL, stage, name)
        assert paired_identity["decision"] == decision
        assert [r["key"] for r in paired] == [r["key"] for r in rows[:8]]
    first.write_bytes(before.replace(b'"yes_id":4', b'"yes_id":3', 1))
    with pytest.raises(ValueError):
        ep.validate_benchmark(tmp_path, MODEL, stage)


def test_synthetic_sealed_pipeline_all_decisions(tmp_path, monkeypatch):
    """Real score writer, admission, receipts, report seals and all four decisions.

    Use short structural fixtures and programmed gates for speed. This tests
    operational custody, not statistical inference on reduced samples.
    """
    from functools import lru_cache

    core = fake_core()
    root, work = tmp_path / "data", tmp_path / "work"
    scores = root / "scores"
    original_manifest = run.manifest

    @lru_cache(maxsize=None)
    def small_manifest(stage, pass_id="primary"):
        if stage == "smoke":
            return original_manifest(stage, pass_id)
        # Each panel retains separate job/decision identities, with two test units.
        groups, summary = original_manifest("d_check", "repeat")
        return groups, {**summary, "panel": stage}

    monkeypatch.setattr(run, "manifest", small_manifest)
    original = run.execute

    def injected(*args, **kw):
        return original(*args, **kw, factory=core.Fake, cuda=core.Device, preflight=core.preflight)

    monkeypatch.setattr(run, "execute", injected)
    monkeypatch.setattr(ep.signal, "signal", lambda *a: None)
    source = root / "operations/attempts"
    source.mkdir(parents=True)
    for i, stage in enumerate(("smoke", "dev", *ep.PANELS)):
        path = None if stage == "smoke" else ep.decision_path(root, MODEL, stage)
        if stage == "smoke":
            assert injected(scores, MODEL, stage, "primary", "bfloat16", "test", limit_families=1) == 3
        elif stage in ep.PANELS:
            status, target, perf = ep.admission(root, work, MODEL)
            assert (status, target) == ("ready", stage)
            assert ep.next_mode(root, MODEL, stage, perf)[0] == "benchmark"
            assert ep.benchmark(root, MODEL, stage, "test") == 3
            job = str(500 + i)
            (source / f"{MODEL}_{stage}_benchmark_{job}.tsv").write_text("partial\t0\t9000000000\t3\n")
            bench = ep.benchmark_record(root, MODEL, stage, job, 0., True)
            ctrl.publish(ep.bench_path(root, MODEL, stage), bench)
            assert ep.next_mode(root, MODEL, stage, perf)[0] == "baseline"
        for j, (mode, names) in enumerate(ctrl.MODES.items()):
            job = str(100 + 2 * i + j)
            for name in names:
                dtype = "float32" if name == "precision" else "bfloat16"
                assert injected(scores, MODEL, stage, name, dtype, "test", decision=path) == 0
            (source / f"{MODEL}_{stage}_{mode}_{job}.tsv").write_text(
                "".join(f"{name}\t0\t2000000000\t0\n" for name in names))
            ctrl.record(root, MODEL, stage, mode, job, 0., 5., 0)
            if stage in ep.PANELS:
                assert ep.next_mode(root, MODEL, stage, perf)[0] == ("precision" if not j else "analysis")
        inputs, _ = ctrl.receipts(root, MODEL, stage)
        out = root / "analysis" / MODEL / stage
        if stage == "smoke":
            report.build(scores, MODEL, stage, out)
        else:
            # Inject predeclared scientific results, while binding the actual pass files.
            out.mkdir(parents=True)
            gate = {"model": MODEL, "stage": stage, "pass": True, "repeat_status": "pass",
                    "precision_status": "pass", "primary_identity_sha256": canonical_hash(inputs["primary"]["identity"]),
                    "pass_done_sha256": {k: ctrl.digest(ctrl.read(scores / MODEL / stage / k / "done.json"))
                                         for k in run.PASSES}}
            metrics = {"gate": gate, "inputs": inputs, "synthetic": True}
            if stage == "dev":
                s = {f"D:{k}": {"AB": {"combined": {"mean": 0., "absolute": 1.}},
                                 "N": {"combined": {"absolute_error": 0.}}} for k in ep.analysis.REPORTS}
                s["L:0"] = {"AB": {"combined": {"absolute": 0.}}}
                gate["triggers"] = {"c": True, "d_check": True}
                metrics.update(saturated={"50": s}, trigger_details=ep.analysis.triggers(s, True))
            (out / "gates.json").write_text(report.dump(gate))
            (out / "metrics.json").write_text(report.dump(metrics))
            (out / "report.md").write_text("Programmed development fixture\n")
            (out / "families.jsonl.gz").write_bytes(b"synthetic")
            if stage in ("dev", "c", "explicit"):
                (out / "curves.png").write_bytes(b"synthetic")
            report.write_seal(out)
        ctrl.analyze(root, MODEL, stage)
    assert ep.admission(root, work, MODEL)[:2] == ("complete", "sequence qualified")
    prior = ctrl.load(work / MODEL / "prior_disposition.json")
    assert prior["disposition"] == "ran"
    for stage in ("d_check", "d"):
        assert ctrl.load(ep.decision_path(root, MODEL, stage))["prior_stage_decision"] == prior
    (work / MODEL / "prior_disposition.json").write_text("{}")
    with pytest.raises(ValueError, match="refusing to replace"):
        ep.admission(root, work, MODEL)
    gate_path = scores / MODEL / "dev/gates.json"
    gate_path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        ep.readiness(root, MODEL, "dev")


@pytest.mark.parametrize("fault", ["precision", "model", "seal", "trigger"])
def test_forged_readiness(tmp_path, monkeypatch, fault):
    model, stage = MODEL, "dev"
    data = observed()["dev"]
    gate = {**data["gate"], "model": MODEL, "stage": "dev", "repeat_status": "pass",
            "precision_status": "pass"}
    if fault == "precision":
        gate["precision_status"] = "pending"
    if fault == "model":
        gate["model"] = "another model"
    raw = report.dump(gate).encode()
    ctrl.publish(tmp_path / "scores" / model / stage / "gates.json", raw)
    ctrl.publish(tmp_path / "operations" / model / stage / "DONE.json",
                 {"model": model, "stage": stage, "report_sha256": "s", "technical_gate_pass": True,
                  "gate_sha256": ctrl.digest(raw), "status": "qualified"})
    monkeypatch.setattr(ctrl, "receipts", lambda *a: (dict.fromkeys(run.PASSES), {}))
    monkeypatch.setattr(ctrl, "sealed_report", lambda *a: (raw, gate, "s"))
    monkeypatch.setattr(report, "_verified_seal", lambda *a: "wrong" if fault == "seal" else "s")
    if fault == "trigger":
        s = {f"D:{k}": {"AB": {"combined": {"mean": 0., "absolute": 0.}},
                         "N": {"combined": {"absolute_error": 0.}}} for k in ep.analysis.REPORTS}
        s["L:0"] = {"AB": {"combined": {"absolute": 0.}}}
        ctrl.publish(tmp_path / "analysis" / model / stage / "metrics.json",
                     {"saturated": {"50": s}, "trigger_details": ep.analysis.triggers(s, True)})
    with pytest.raises(ValueError):
        ep.readiness(tmp_path, model, stage)


def test_pending_other_model_cannot_invalidate_accepted_worker(tmp_path, monkeypatch):
    c = mock_config(tmp_path)
    monkeypatch.setattr(ep, "scheduler", lambda: (0, {}, {}))
    monkeypatch.setattr(ep, "output", lambda *a, **kw: "999")
    ep.submit(c, MODEL, "c", "benchmark", 15)
    name = ep.schedule_name(MODEL, "c", "benchmark")
    (tmp_path / "submissions/EPX-c-benchmark-gemma4-31b-it.pending.json").write_bytes(b"{")
    assert ep.ledger(c, name)["999"]["model"] == MODEL
    with pytest.raises(json.JSONDecodeError):
        ep.ledger(c)


def test_transient_read_only_query_retries(monkeypatch):
    k = iter([subprocess.TimeoutExpired([], 1), (8, {}, {})])

    def inventory():
        result = next(k)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(ep, "scheduler_snapshot", inventory)
    monkeypatch.setattr(ep.time, "sleep", lambda _: None)
    assert ep.scheduler() == (8, {}, {})


@pytest.mark.parametrize("visibility", ["missing", "nonterminal"])
def test_stale_inventory_does_not_overcommit_shared_capacity(tmp_path, monkeypatch, visibility):
    c = mock_config(tmp_path)
    calls, accounting = [], {}

    def accepted(*args, **kwargs):
        calls.append(args)
        return str(100 + len(calls))

    monkeypatch.setattr(ep, "scheduler", lambda: (47, {}, accounting))
    monkeypatch.setattr(ep, "output", accepted)
    for i, model in enumerate(run.MODEL_TAGS):
        status = ep.submit(c, model, "c", "benchmark", 15)
        if i == 0:
            assert "submitted" in status
            if visibility == "nonterminal":
                accounting["101"] = (ep.schedule_name(model, "c", "benchmark"), "PENDING", "0:0")
        else:
            assert "capacity" in status
    assert len(calls) == 1
