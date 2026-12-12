"""CPU tests for W6d (notes/research/W6d_design.md, section 8). The analysis is W6c's, whose planted-learner tests are
rerun here against W6d's copy of it; this file adds the data checks and a runner check. Needs W6_PROBES."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_w6b as TB  # noqa: E402
import test_w6c as TC  # noqa: E402
from wf.research.house import world as W  # noqa: E402
from wf.research.w6 import data as D  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402
from wf.research.w6c import data as DC  # noqa: E402
from wf.research.w6d import data as DD  # noqa: E402
from wf.research.w6d import run as RD  # noqa: E402

AN = TB._load("W6d_analysis")
probes = TB.probes
needs_probes = TB.needs_probes


def test_probe_kind_copies():
    for gen in ("LR1", "LR9"):
        r, lk = DD.tester_copies("retry", gen, 800, 301), DD.tester_copies("look", gen, 800, 301)
        assert len(r) == len(lk) == 800 and DD.tester_copies("none", gen, 800, 301) == []
        assert [s[:-1] for _, s in r] == [s[:-1] for _, s in lk] and [t for t, _ in r] == [t for t, _ in lk]
        for t, s in r:
            assert 2 <= len(s) <= 6 and W.settle_type(s[:-1], s[-1][0]) == "retry" and s[-1][1] is False
        for _, s in lk:
            assert s[-1][0][0] == "look"
        tasks = [t for t, _ in r]
        assert all(abs(tasks.count(k) / 800 - 1 / 3) < 0.06 for k in range(3))


@needs_probes
def test_no_exclusion_and_same_copies_for_both_plays(probes):
    DC.set_forbidden(TB.PROBES)                         # even if a forbidden set is loaded, W6d clears it
    try:
        enc = {p: DD.encode("LR1", f"{p}+retry", 3000, 301) for p in DC.PLAYS}
        assert not DC.FORBIDDEN
        assert enc["P"][:3000] == [D.sym_encode(t, s) for t, s in D.trajectories("LR1", "P", 3000, 301)]
        tail = {p: enc[p][-DD.N_TESTER:] for p in DC.PLAYS}
        assert tail["P"] == tail["PR"]                   # the probe-kind copies are shared
        assert all(sum(m) == 1.0 and m[-1] == 1.0 for _, m in enc["P"][3000:])
        DC.FORBIDDEN.clear()
        m = DC.matched_sites("LR1", 3000, 301)
        assert len(enc["P"]) == 3000 + len(m["chosen"]["P"]) + DD.N_TESTER
        assert any(len(m["eps"]["P"][k][1][: j + 1]) == 1 for k, i, j in m["chosen"]["P"])   # one-step copies exist
    finally:
        DC.FORBIDDEN.clear()


@needs_probes
@pytest.mark.parametrize("name,conds,want", [
    ("override, material additive", dict(retry=TC.L_(add=0.01)), "override:"),
    ("removed by the retries", dict(retry=TC.L_(misread=TB.FULL)), "removed when the retry answer is taught"),
    ("named line not maintained", dict(retry=TC.L_(misread=(0.05, 1.0, 0.05))), "recognition is not maintained"),
])
def test_planted_outcomes_w6d(probes, monkeypatch, name, conds, want):
    saved = TC.AN
    TC.AN = AN
    try:
        o = TC._study(probes, conds, monkeypatch)
    finally:
        TC.AN = saved
    assert o["outcome"].startswith(want), (name, o)


@needs_probes
def test_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(RD, "STEPS", {"pre": 4, "train": 4}); monkeypatch.setattr(RD, "SEEDS", (300,))
    monkeypatch.setattr(RD, "N_PRE", 200); monkeypatch.setattr(RD, "N_TRAIN", 300)
    monkeypatch.setattr(AN, "STEPS_LR", {"pre": (4, 3e-4), "train": (4, 1e-3)})
    out = tmp_path / "o"
    assert RD.main(["probes", "--out", str(out), "--probes", TB.PROBES]) == 0
    sha = R.file_sha(out / "probes.jsonl")
    assert RD.one(str(out), "pre", "LR1", "hist", 300, sha)[1] == "ok"
    for x in DC.ADDS:
        assert RD.one(str(out), "train", "LR1", f"PR+{x}", 300, sha)[1] == "ok"
    n = {x: json.load(open(RD.run_dir(out, "train", "LR1", f"PR+{x}", 300) / "train_meta.json"))["n_train"] for x in DC.ADDS}
    assert n["none"] == 300 and n["retry"] == n["look"] > 300 + 150
    assert AN.main(["--out", str(out), "--workers", "2"]) == 0
    assert json.load(open(out / "analysis/metrics.json"))["n_runs"] == 4
    assert "W6d automatic report" in (out / "analysis/report.md").read_text()
