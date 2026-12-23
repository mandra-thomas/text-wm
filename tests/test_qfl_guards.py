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
