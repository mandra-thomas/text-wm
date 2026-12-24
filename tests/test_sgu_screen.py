"""CPU-only checks. Fake responses are deterministic functions of the rational targets."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math

import numpy as np
import pytest

from wf.research.sgu_screen import design, metrics as m, planted, release, run
from wf.evidence_processing.stimuli import canonical_hash


@lru_cache(maxsize=1)
def lookup():
    return {row["prompt_sha256"]: planted.logit(row["yes_target"]) for row in design.generate()[1]}


class Device:
    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def max_memory_allocated():
        return 100


class Fake:
    calls = 0

    def __init__(self, tag, dtype, gpu):
        self.spec = run.base._spec(tag)
        self.dtype, self.gpu = dtype, gpu
        self.scored = False

    def load(self):
        pass

    def metadata(self):
        files = {k: {"bytes": 1, "sha256": canonical_hash(k)}
                 for k in ("model.safetensors.index.json", "mock.safetensors")}
        return {"source_weights": {"files": files, "sha256": canonical_hash(files)},
                "tf32": False, "autocast": False, "attn": "sdpa", "use_cache": False,
                "normalization_dtype": "float64", "batch_size": 1, "padding": "none",
                "parameter_counts_by_dtype": {"torch."+self.dtype: 200},
                "activation_dtypes": [{"name": f"model.layers.{i}.down_proj",
                                       "input": "torch."+self.dtype, "output": "torch."+self.dtype}
                                      for i in range(3)] if self.scored else None,
                "model": design.TAG, "dtype": self.dtype, "hf_id": self.spec.hf_id,
                "torch": run.base.STACK[0], "transformers": run.base.STACK[1], "gpu": self.gpu,
                "revision": self.spec.revision, "model_config_sha256": canonical_hash(self.dtype),
                "chat_template_sha256": canonical_hash("fixed"),
                "template_options_sha256": hashlib.sha256(json.dumps(self.spec.record(), sort_keys=True).encode()).hexdigest(),
                "yes_id": 4 if self.scored else None, "no_id": 5 if self.scored else None,
                "logits_dtype": "torch."+self.dtype if self.scored else None}

    def score(self, messages):
        Fake.calls += 1
        self.scored = True
        digest = design.bg._hash(messages)
        logit = lookup()[digest]
        normalizer = math.log1p(math.exp(logit))-math.log(.9)
        return {"raw_logit_yes": logit, "raw_logit_no": 0., "L_raw": logit,
                "mass": .9, "logp_yes": logit-normalizer, "logp_no": -normalizer,
                "n_tokens": 300, "yes_id": 4, "no_id": 5, "input_sha256": digest}


def preflight(adapter, rows):
    return {r["key"]: (r["prompt_sha256"], 300, 4, 5) for r in rows}


def execute(root, stage="technical", path="primary", pin=None, stop=False, adapter=Fake):
    return run.score(root, stage, path, "H200" if path == "precision" else "H100", pin, stop,
                     factory=adapter, cuda=Device, preflight=preflight)


def test_roster_and_oracle(tmp_path):
    assert design.verify_frozen() == design.write_manifest(tmp_path)["manifest"]
    assert design.oracle()["constant_share"] == "1/2"
    assert [sum(map(len, design.partition(s, "primary"))) for s in ("technical", *design.SPLITS)] == [240, 576, 4032]
    assert [sum(map(len, design.partition(s, "repeat"))) for s in ("technical", *design.SPLITS)] == [240, 72, 168]
    rows = design.partition("practice", "primary")[0]
    assert [r["kind"] for r in rows] == ["decision"]*32+["posterior"]*20+["plain"]*24+["random"]*8
    assert all("poster|" in r["unit"] for r in rows[:52]+rows[-8:])
    assert [r["target"] for r in rows[:32] if r["unit"].endswith("|O|y")] == [
        "18/25", "2/25", "2/5", "2/5", "2/25", "18/25", "2/5", "2/5"]
    assert design.generate()[2]["messages_sha256"] == design.REFERENCE


def test_control_counterexamples():
    results = planted.checks(draws=8)
    assert results["planted_bootstrap"]["valid"] == 8
    assert results["decision"]["constant"]["half_recovered"]
    assert not results["decision"]["constant"]["even_use"]["pass"]
    assert not results["decision"]["cue_only"]["combining"]["pass"]
    assert results["decision"]["constant"]["fixed_stakes"]["0.4"]["attempt_fraction"] == 0
    # A model competent only on reversed cues can pass the pooled gate.
    half = m.decision(np.tile(np.r_[np.full(4, .4), m.TARGET[4:]], (48, 1)))
    assert half["share"] == .75 and half["blocks"]["helpful"]["share"] == .5
    assert half["even_use"]["mean"] == pytest.approx(.4)
    assert half["combining"]["mean"] == pytest.approx(.2)
    assert m.share(np.ones((48, 8))) < m.share(np.full((48, 8), .8))
    assert m.share(np.tile(m.TARGET, (48, 1))) == 1
    assert m.share(np.tile(m.BASE, (48, 1))) == 0


def test_calibration_and_separate_reversal():
    cal, practice = map(planted.synthetic, design.SPLITS)
    for row in cal:
        if row["question"] == "S":
            row["score"]["L_raw"] = 0.
    maps = m.calibrate(cal)
    assert maps["pass"] and not maps["S"]["pass"]
    for row in practice:
        if row["kind"] == "random" and row["unit"].endswith("|A|open|O|n"):
            row["score"]["L_raw"] = 5.
    out = m.practice(practice, maps)
    assert out["gates"]["share"] and not out["gates"]["reversed_n_A"] and not out["pass"]
    assert out["gates"]["reversed_y_A"]
    for row in cal:
        row["score"]["L_raw"] = 0.
    assert not m.calibrate(cal)["pass"]
    assert m.bootstrap(cal, practice, 8)["interval"] is None


def test_orientation_mass_numerics():
    rows = planted.synthetic("practice")[:168]
    other = [{**r, "score": dict(r["score"])} for r in rows]
    other[3]["score"]["L_raw"] += .15
    assert not m.numerical(rows, other, "practice", "repeat")["pass"]
    for r in other:
        if r["question"]+r["polarity"] == "On":
            r["score"]["mass"] = .49
    assert m.mass(other)["medians"]["all"] == .9 and not m.mass(other)["pass"]
    x = m.arrays(rows, "O")
    assert np.allclose(x[:, :, 0], x[:, :, 1])
    x[0, 13, 1] = x[0, 16, 1]
    assert m.settled(x) == {"y": 2, "n": 1}


@pytest.mark.parametrize("mode", ["family", "marker", "wrong_gpu", "unbound"])
def test_interruption_tamper(tmp_path, mode):
    if mode == "unbound":
        with pytest.raises(ValueError, match="first.json"):
            execute(tmp_path)
        return
    assert execute(tmp_path, stop=True) == 3
    root = run.folder(tmp_path, "technical", "primary")
    if mode == "wrong_gpu":
        with pytest.raises(ValueError, match="device"):
            run.score(tmp_path, "technical", "primary", "H200")
        return
    file = root / ("families/technical-000.json" if mode == "family" else "first.json")
    file.write_text("{}")
    with pytest.raises(ValueError, match="interrupted family"):
        execute(tmp_path)


def test_end_to_end_read_barrier(tmp_path, monkeypatch):
    Fake.calls = 0
    assert execute(tmp_path, stop=True) == 3 and Fake.calls == 120
    first = run.folder(tmp_path, "technical", "primary") / "families/technical-000.json"
    digest = run.base._digest(first)
    assert execute(tmp_path) == 0 and Fake.calls == 240 and run.base._digest(first) == digest
    assert execute(tmp_path, path="repeat") == 0
    with pytest.raises(ValueError, match="missing"):
        release.admit(tmp_path)
    assert execute(tmp_path, path="precision") == 0
    assert release.admit(tmp_path)
    pin = run.base._digest(tmp_path / "technical/gate.json")
    with pytest.raises(ValueError, match="external digest"):
        execute(tmp_path, "development", pin="0"*64)
    for path in run.PASSES:
        assert execute(tmp_path, "development", path, pin) == 0
    assert Fake.calls == 5808
    for path in run.PASSES:
        directory = run.folder(tmp_path, "practice", path)
        directory.rename(directory.with_name("inaccessible"))
    assert release.fit(tmp_path, pin)
    maps = run.base._digest(tmp_path / "calibration/maps.json")
    with pytest.raises(ValueError, match="external digest"):
        release.analyze(tmp_path, pin, "0"*64)
    for path in run.PASSES:
        directory = run.folder(tmp_path, "practice", path)
        directory.with_name("inaccessible").rename(directory)
    bootstrap = m.bootstrap
    monkeypatch.setattr(m, "bootstrap", lambda a, b: bootstrap(a, b, 8))
    assert release.analyze(tmp_path, pin, maps)
    result = run.base._read(tmp_path / "practice/metrics.json")
    assert result["pass"] and not any(result["gate_changes"].values())
    assert len(result["results"]) == 7
    with pytest.raises(ValueError, match="already exists"):
        release.analyze(tmp_path, pin, maps)
    first.write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        release.require_technical(tmp_path, pin)
