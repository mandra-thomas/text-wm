"""Temporary receipts only. These tests never load model weights or archive scores."""
import json
import pytest

from pace import EPROC_control as control

MODEL = "qwen3-8b"


def fixture(root, monkeypatch, stage="smoke", slow=False, failed=False, pending=False):
    data = {}
    digests = {}
    for name in ("primary", "repeat", "precision"):
        identity = {"model": MODEL, "stage": stage, "pass_id": name}
        seconds = {"primary": [1, 3], "repeat": [4 if not slow else 2000, 2],
                   "precision": [5, 6]}[name]
        done = {"identity_sha256": control.canonical_hash(identity), "key_count": 368,
                "gpu": "device", "load_seconds": 10, "timings": [{"seconds": s} for s in seconds]}
        data[name] = {"identity": identity, "done": done}
        path = root / "scores" / MODEL / stage / name / "done.json"
        control.publish(path, done)
        digests[name] = control.digest(path.read_bytes())

    def reader(folder, model, requested, name):
        assert folder == root / "scores" and model == MODEL and stage == requested
        return [], data[name]["identity"], data[name]["done"]

    monkeypatch.setattr(control, "read_pass", reader)
    for j, mode in enumerate(control.MODES):
        path = control.op_path(root, MODEL, stage, mode)
        attempt = path.parent / "attempts" / f"{path.stem}_{j}.tsv"
        attempt.parent.mkdir(parents=True, exist_ok=True)
        attempt.write_text("".join(f"{name}\t1\t1000000001\t0\n" for name in control.MODES[mode]))
        control.record(root, MODEL, stage, mode, str(j), 11, 90, 0)

    out = root / "analysis" / MODEL / stage
    out.mkdir(parents=True)
    gate = {"model": MODEL, "stage": stage, "pass": not failed and not pending,
            "repeat_status": "pass", "precision_status": "pending" if pending else "fail" if failed else "pass",
            "pass_done_sha256": digests,
            "primary_identity_sha256": data["primary"]["done"]["identity_sha256"]}
    (out / "gates.json").write_text(json.dumps(gate) + "\n")
    (out / "metrics.json").write_text(json.dumps({"gate": gate, "inputs": data}))
    (out / "report.md").write_text("Synthetic receipt test only.\n")
    (out / "SHA256SUMS").write_text("".join(
        f"{control.digest(p.read_bytes())}  {p.name}\n" for p in sorted(out.iterdir())))
    return out, root / "operations" / MODEL / stage


def test_resumed_analysis_uses_measured_inputs_and_rounds_up(tmp_path, monkeypatch):
    out, target = fixture(tmp_path, monkeypatch)
    control.analyze(tmp_path, MODEL, "smoke")
    control.analyze(tmp_path, MODEL, "smoke")
    assert control.budget(tmp_path, MODEL, "baseline") == 16
    assert control.budget(tmp_path, MODEL, "precision") == 15
    plan = control.load(target / "SCHEDULE.json")
    assert plan["modes"]["baseline"]["projected_seconds_before_allowance"] == 231
    assert plan["modes"]["precision"]["projected_seconds_before_allowance"] == 33
    assert plan["signal_lead_seconds"] == 300
    assert plan["execution_allowance_seconds"] == 300
    assert plan["modes"]["precision"]["minutes"] >= 15
    assert plan["modes"]["baseline"]["minutes"] * 60 - 300 >= 1.3 * 231 + 300
    decision = control.load(tmp_path / "decisions" / f"{MODEL}_dev.json")
    assert decision["gate_sha256"] == {"smoke": control.digest((out / "gates.json").read_bytes())}
    assert decision["stages"] == ["dev"] and decision["authorized"] is True
    assert control.load(target / "launchgate.json")["pass"] is True
    assert (tmp_path / "scores" / MODEL / "smoke" / "gates.json").read_bytes() == (out / "gates.json").read_bytes()


@pytest.mark.parametrize("slow,failed,status", [(False, True, "failed_gate"),
                                               (True, False, "pending_scheduler_limit")])
def test_scientific_failure_and_scheduling_stop_are_distinct(tmp_path, monkeypatch, slow, failed, status):
    _, target = fixture(tmp_path, monkeypatch, slow=slow, failed=failed)
    control.analyze(tmp_path, MODEL, "smoke")
    assert control.load(target / "DONE.json")["status"] == status
    assert control.load(target / "launchgate.json")["pass"] is False
    assert not (tmp_path / "decisions").exists()
    with pytest.raises(ValueError, match="blocked"):
        control.budget(tmp_path, MODEL, "baseline")


def test_missing_precision_cannot_be_reclassified(tmp_path, monkeypatch):
    _, target = fixture(tmp_path, monkeypatch, pending=True)
    with pytest.raises(ValueError, match="numerical checks"):
        control.analyze(tmp_path, MODEL, "smoke")
    assert not (target / "DONE.json").exists()


@pytest.mark.parametrize("change", ["partial", "gate", "done", "timing", "extra"])
def test_refuse_stale_or_incomplete_report(tmp_path, monkeypatch, change):
    out, target = fixture(tmp_path, monkeypatch)
    if change == "partial":
        (out / "SHA256SUMS").unlink()
    elif change == "gate":
        (out / "gates.json").write_text("{}")
    elif change == "done":
        original = tmp_path / "scores" / MODEL / "smoke" / "repeat" / "done.json"
        original.write_bytes(original.read_bytes() + b" ")
    elif change == "timing":
        control.op_path(tmp_path, MODEL, "smoke", "precision").write_text("{}")
    else:
        (out / "unexpected").write_text("not sealed")
    with pytest.raises((KeyError, ValueError)):
        control.analyze(tmp_path, MODEL, "smoke")
    assert not (target / "DONE.json").exists()


def test_development_has_no_outgoing_allocation(tmp_path, monkeypatch):
    _, target = fixture(tmp_path, monkeypatch, stage="dev")
    control.analyze(tmp_path, MODEL, "dev")
    assert control.load(target / "DONE.json")["stage"] == "dev"
    assert not (target / "launchgate.json").exists()
    assert not (tmp_path / "decisions").exists()


def test_attempt_journal_preserves_partial_runtime_and_exit_code(tmp_path):
    path = control.op_path(tmp_path, MODEL, "smoke", "baseline")
    attempt = path.parent / "attempts" / f"{path.stem}_123.tsv"
    attempt.parent.mkdir(parents=True)
    attempt.write_text("partial\t1000000000\t4500000000\t3\n")
    control.record(tmp_path, MODEL, "smoke", "baseline", "123", 0, 5, 3)
    timing = control.load(attempt.with_suffix(".json"))["invocations"][0]
    assert timing["seconds"] == 3.5 and timing["returncode"] == 3
    assert not path.exists()
    with pytest.raises(ValueError, match="replace"):
        control.record(tmp_path, MODEL, "smoke", "baseline", "123", 0, 6, 3)


def test_changed_schedule_cannot_authorize_gpu(tmp_path, monkeypatch):
    _, target = fixture(tmp_path, monkeypatch)
    control.analyze(tmp_path, MODEL, "smoke")
    (target / "SCHEDULE.json").write_text("{}")
    with pytest.raises(ValueError, match="unbound"):
        control.budget(tmp_path, MODEL, "baseline")


def test_mismatched_gpu_requires_new_measured_timing(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    control.analyze(tmp_path, MODEL, "smoke")
    with pytest.raises(ValueError, match="measured smoke hardware"):
        control.budget(tmp_path, MODEL, "baseline", "H100")
