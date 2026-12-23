"""QFL test 8: a prefix cache that is not off, or an observed GPU that differs from card_choice.json, makes run.py and
qual.py exit non-zero before any episode or score row is written."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from wf.research.ds.models import DSRModel
from wf.research.qfl import qual, run

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "NVIDIA A40"


def _base(tmp_path: Path, model: str) -> Path:
    b = tmp_path / "base"
    (b / "card" / model).mkdir(parents=True)
    (b / "card" / model / "card_choice.json").write_text(json.dumps({"model": model, "device": DEVICE}))
    if model == "qwen3.5-9b":
        (b / "calib" / model).mkdir(parents=True)
        for n in ("qfl_thresholds_outcome.json", "qfl_thresholds_outcome.json.sha256"):
            shutil.copy(ROOT / "data/qfl/qwen3.5-9b" / n, b / "calib" / model / n)
    return b


def _rows_written(b: Path) -> int:
    n = 0
    for p in b.rglob("*.jsonl"):
        if p.name.startswith(("episodes_", "scores_")):
            n += sum(1 for x in p.read_text().splitlines() if x.strip())
    return n


def _force_cache_on(monkeypatch, how: str):
    if how == "property":   # every assignment of False is ignored
        monkeypatch.setattr(DSRModel, "use_prefix_cache", property(lambda s: True, lambda s, v: None), raising=False)
    else:                   # the G0 turns the cache on and the reset does nothing
        orig = DSRModel.g0_check

        def g0(self, groups):
            r = orig(self, groups)
            self.use_prefix_cache = True
            return r

        monkeypatch.setattr(DSRModel, "g0_check", g0)
        monkeypatch.setattr(run, "reset_prefix_cache", lambda wm: None)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    monkeypatch.setenv("SLURM_JOB_ID", "77")


@pytest.mark.parametrize("how", ["property", "g0_and_noop_reset"])
def test_run_refuses_prefix_cache(tmp_path, monkeypatch, how):
    b = _base(tmp_path, "qwen3.5-9b")
    monkeypatch.setenv("QFL_MOCK_DEVICE", DEVICE)
    _force_cache_on(monkeypatch, how)
    rc = run.main(["dev", "--base", str(b), "--model", "qwen3.5-9b", "--mock", "--conf-walltime-s", "3600"])
    assert rc == run.EXIT_PCACHE and _rows_written(b) == 0
    assert not (b / "qfl_devsmoke").exists() and not (b / "gates").exists()


def test_run_refuses_device_mismatch(tmp_path, monkeypatch):
    b = _base(tmp_path, "qwen3.5-9b")
    monkeypatch.setenv("QFL_MOCK_DEVICE", "NVIDIA H200")
    rc = run.main(["dev", "--base", str(b), "--model", "qwen3.5-9b", "--mock", "--conf-walltime-s", "3600"])
    assert rc == run.EXIT_DEVICE and _rows_written(b) == 0 and not (b / "qfl_dev").exists()


def test_qual_refuses_prefix_cache(tmp_path, monkeypatch):
    b = _base(tmp_path, "mistral-7b-v0.3")
    monkeypatch.setenv("QFL_MOCK_DEVICE", DEVICE)
    _force_cache_on(monkeypatch, "property")
    rc = qual.main(["--base", str(b), "--model", "mistral-7b-v0.3", "--mock"])
    assert rc == run.EXIT_PCACHE and _rows_written(b) == 0 and not (b / "calib").exists()


def test_qual_refuses_device_mismatch(tmp_path, monkeypatch):
    b = _base(tmp_path, "mistral-7b-v0.3")
    monkeypatch.setenv("QFL_MOCK_DEVICE", "NVIDIA H100 80GB HBM3")
    rc = qual.main(["--base", str(b), "--model", "mistral-7b-v0.3", "--mock"])
    assert rc == run.EXIT_DEVICE and _rows_written(b) == 0 and not (b / "qfl_qual").exists()


def test_qual_restores_frozen_scorer(tmp_path, monkeypatch):
    """After a qualification call the frozen scorer's module attributes are the originals again."""
    from wf.research.ds_pa import score as yn

    before = (yn._append_jsonl, yn.expand_state_queries, yn.time, DSRModel.score_group, DSRModel.g0_check)
    b = _base(tmp_path, "mistral-7b-v0.3")
    monkeypatch.setenv("QFL_MOCK_DEVICE", "NVIDIA H100 80GB HBM3")
    qual.main(["--base", str(b), "--model", "mistral-7b-v0.3", "--mock"])
    assert (yn._append_jsonl, yn.expand_state_queries, yn.time, DSRModel.score_group, DSRModel.g0_check) == before


# ------------------------------------------------------------------------------- round-1 review fixes
def _qual_files(b: Path, model: str):
    qd = b / "qfl_qual" / model
    scores = [json.loads(x) for f in sorted(qd.glob("scores_*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    done = [json.loads(x) for f in sorted(qd.glob("done_*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    return scores, done


def test_qual_signal_during_a_state_stops_cleanly_and_resumes(tmp_path, monkeypatch):
    """H1: SIGUSR1 while a state is scored gives exit 3 (not OverflowError), a done marker for that state, and no
    duplicated score rows after the resume."""
    import signal as _signal

    model = "mistral-7b-v0.3"
    b = _base(tmp_path, model)
    monkeypatch.setenv("QFL_MOCK_DEVICE", DEVICE)
    old = {s: _signal.getsignal(s) for s in (_signal.SIGUSR1, _signal.SIGTERM)}
    orig = DSRModel.score_group
    n = {"calls": 0}

    def score_group(self, messages_list, meta_list=None):
        n["calls"] += 1
        if n["calls"] == 3:
            os.kill(os.getpid(), _signal.SIGUSR1)   # arrives while the third state is being scored
        return orig(self, messages_list, meta_list)

    monkeypatch.setattr(DSRModel, "score_group", score_group)
    try:
        rc = qual.main(["--base", str(b), "--model", model, "--mock"])
        assert rc == run.EXIT_STOP
        scores, done = _qual_files(b, model)
        assert len(done) == 3 and all(isinstance(r["time"], int) for r in done)
        assert {r["state_id"] for r in scores} == {r["state_id"] for r in done}     # no torn state
        monkeypatch.setattr(DSRModel, "score_group", orig)
        rc2 = qual.main(["--base", str(b), "--model", model, "--mock"])
        assert rc2 == run.EXIT_DONE
        scores, done = _qual_files(b, model)
        keys = [r["key"] for r in scores]
        assert len(keys) == len(set(keys)) and len(done) > 3
    finally:
        for s, h in old.items():
            _signal.signal(s, h)


def test_qual_g0_systemexit_gives_exit5_and_status(tmp_path, monkeypatch):
    """H2: the frozen outcome G0 refuses with SystemExit(<message>); qual exits 5 and writes the status marker."""
    from wf.research.ds_pa import score_outcome

    model = "mistral-7b-v0.3"
    b = _base(tmp_path, model)
    monkeypatch.setenv("QFL_MOCK_DEVICE", DEVICE)

    def bad_g0(self, groups):
        raise SystemExit(f"{self.tag}: G0 failed — outcome first tokens differ across actions: [('a', 'b')]")

    monkeypatch.setattr(score_outcome, "_g0", bad_g0)
    rc = qual.main(["--base", str(b), "--model", model, "--mock"])
    assert rc == run.EXIT_G0 and _rows_written(b) == 0
    st = json.loads((b / "status" / f"{model}.json").read_text())
    assert st["status"] == "not assessable (G0 failed)" and "first tokens differ" in st["detail"]["error"]


def test_qwen35_thresholds_pinned_to_committed_file(tmp_path):
    """H3: a Qwen3.5-9B threshold file other than the committed one is refused even with a matching .sha256."""
    model = "qwen3.5-9b"
    b = _base(tmp_path, model)
    assert run.sha256_file(ROOT / run.QWEN35_COMMITTED) == run.QWEN35_OUTCOME_SHA256
    _, sh = run.load_thresholds(b, model)
    assert sh["outcome"]["sha256"] == run.QWEN35_OUTCOME_SHA256
    p = run.threshold_file(b, model)
    rec = json.loads(p.read_text())
    rec["models"][model]["blind"]["tau_fpr10"] += 1 / 64
    p.write_text(json.dumps(rec))
    Path(str(p) + ".sha256").write_text(run.sha256_file(p) + "\n")
    with pytest.raises(run.Refused):
        run.load_thresholds(b, model)


def test_done_lock_stale_takeover(tmp_path):
    """M2: a fresh DONE.lock blocks; one older than LOCK_STALE_S is taken over."""
    lock = tmp_path / "DONE.lock"
    assert run.take_done_lock(lock, "m") is True and lock.read_text() == "77"
    assert run.take_done_lock(lock, "m") is False
    old = os.path.getmtime(lock) - run.LOCK_STALE_S - 10
    os.utime(lock, (old, old))
    assert run.take_done_lock(lock, "m") is True


def test_dev_resume_refuses_other_commit(tmp_path, monkeypatch):
    """M4: a development resume whose HEAD differs from the dev run_meta commit is refused before any row."""
    model = "qwen3.5-9b"
    b = _base(tmp_path, model)
    monkeypatch.setenv("QFL_MOCK_DEVICE", DEVICE)
    _, sh = run.load_thresholds(b, model)
    meta = run.new_run_meta(model, "dev", DEVICE, sh)
    meta["commit"] = "0" * 40
    (b / "qfl_dev" / model).mkdir(parents=True)
    (b / "qfl_dev" / model / "run_meta.json").write_text(json.dumps(meta))
    rc = run.main(["dev", "--base", str(b), "--model", model, "--mock", "--conf-walltime-s", "3600"])
    assert rc == run.EXIT_REFUSED and _rows_written(b) == 0 and not (b / "qfl_devsmoke").exists()
